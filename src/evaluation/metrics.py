"""
Benchmark scores from section 6 of Wiese et al. (2019).

All scores compare one historical series ``real`` of shape ``(T, N)`` with a
set of generated paths ``generated`` of shape ``(M, T', N)`` (a single path of
shape ``(T', N)`` is also accepted). Lower is better; a perfect generator
scores zero up to sampling noise.

The paper leaves some aggregation details open. The choices made here:
distributional and dependence scores are computed per series and averaged over
the N series (as the paper does explicitly for skewness and kurtosis), and the
cross-correlation scores use the Frobenius norm.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

SCORE_NAMES = ['epdf', 'skew', 'kurtosis', 'acf_x', 'acf_r', 'cross_corr_x', 'cross_corr_r']
# Not in the paper: its distributional scores only look at levels, so they cannot see
# whether daily changes have the right tails or whether their size clusters in time.
EXTRA_SCORE_NAMES = ['skew_r', 'kurtosis_r', 'acf_abs_r']


def _as_paths(generated):
    generated = np.asarray(generated, dtype=float)
    return generated[None] if generated.ndim == 2 else generated


def _pooled(paths):
    """Concatenate paths along time: (M, T, N) -> (M * T, N)."""
    return paths.reshape(-1, paths.shape[-1])


def autocorrelation(x, max_lag):
    """
    Autocorrelation function along the time axis for lags 1..max_lag.

    Parameters
    ----------
    x : ndarray, shape (..., T, N)

    Returns
    -------
    ndarray, shape (..., max_lag, N)
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=-2, keepdims=True)
    variance = (x * x).sum(axis=-2)
    variance = np.where(variance > 0, variance, np.nan)
    lags = [(x[..., lag:, :] * x[..., :-lag, :]).sum(axis=-2) / variance for lag in range(1, max_lag + 1)]
    return np.stack(lags, axis=-2)


def _mean_acf(paths, max_lag):
    """ACF averaged over paths; constant paths have no ACF and are skipped (nan if all are)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(autocorrelation(paths, max_lag), axis=0)


def _correlation(x):
    """Cross-correlation matrix of the columns of x; nan for constant columns."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.atleast_2d(np.corrcoef(x, rowvar=False))


def epdf_score(real, generated, per_bin=20):
    """
    Absolute difference of the empirical densities.

    Bins are historical quantiles with about ``per_bin`` historical observations
    each, the outer two extended to infinity. Sum over bins of the absolute
    difference in probability mass, averaged over series (0 = identical, 2 = disjoint).
    """
    real, pooled = np.asarray(real, dtype=float), _pooled(_as_paths(generated))
    n_bins = max(2, len(real) // per_bin)
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    score = 0.0
    for j in range(real.shape[1]):
        edges = np.unique(np.quantile(real[:, j], quantiles))
        mass_real = np.bincount(np.searchsorted(edges, real[:, j]), minlength=len(edges) + 1) / len(real)
        mass_gen = np.bincount(np.searchsorted(edges, pooled[:, j]), minlength=len(edges) + 1) / len(pooled)
        score += np.abs(mass_real - mass_gen).sum()
    return score / real.shape[1]


def skew_score(real, generated):
    """Mean absolute difference of the skewness of each series."""
    return float(np.mean(np.abs(stats.skew(real, axis=0) - stats.skew(_pooled(_as_paths(generated)), axis=0))))


def kurtosis_score(real, generated):
    """Mean absolute difference of the (excess) kurtosis of each series."""
    return float(np.mean(np.abs(stats.kurtosis(real, axis=0) - stats.kurtosis(_pooled(_as_paths(generated)), axis=0))))


def acf_score(real, generated, max_lag):
    """
    Euclidean norm over lags 1..max_lag of the difference between the historical
    ACF and the mean ACF of the generated paths, averaged over series.
    """
    difference = autocorrelation(real, max_lag) - _mean_acf(_as_paths(generated), max_lag)
    return float(np.mean(np.linalg.norm(difference, axis=0)))


def cross_correlation_score(real, generated):
    """Frobenius norm of the difference between the cross-correlation matrices."""
    return float(np.linalg.norm(_correlation(real) - _correlation(_pooled(_as_paths(generated)))))


def compute_scores(real, generated, acf_lags=32, acf_return_lags=1):
    """
    The seven benchmark scores of the paper for levels ``x`` (log-DLVs or
    log-implied volatilities) and their first differences ``r`` (log-returns).

    Three further scores, which are not in the paper, look at the daily changes:
    their skewness and kurtosis, and the ACF of their absolute value over the
    first 10 lags (clustering of large moves).

    Returns
    -------
    dict with keys ``SCORE_NAMES + EXTRA_SCORE_NAMES``
    """
    real = np.asarray(real, dtype=float)
    generated = _as_paths(generated)
    real_returns, generated_returns = np.diff(real, axis=0), np.diff(generated, axis=1)
    acf_lags = min(acf_lags, len(real) - 2, generated.shape[1] - 2)
    return {
        'epdf': epdf_score(real, generated),
        'skew': skew_score(real, generated),
        'kurtosis': kurtosis_score(real, generated),
        'acf_x': acf_score(real, generated, acf_lags),
        'acf_r': acf_score(real_returns, generated_returns, acf_return_lags),
        'cross_corr_x': cross_correlation_score(real, generated),
        'cross_corr_r': cross_correlation_score(real_returns, generated_returns),
        'skew_r': skew_score(real_returns, generated_returns),
        'kurtosis_r': kurtosis_score(real_returns, generated_returns),
        'acf_abs_r': acf_score(np.abs(real_returns), np.abs(generated_returns), min(acf_lags, 10)),
    }


def selection_score(scores, n_series):
    """
    Single number used to pick the best generator during training: the sum of
    the seven scores, with the cross-correlation scores divided by the number
    of series so that they are on the scale of one matrix entry. The paper
    selects the best parameters but does not say how the scores are combined.
    """
    total = sum(scores[name] for name in ['epdf', 'skew', 'kurtosis', 'acf_x', 'acf_r'])
    total += (scores['cross_corr_x'] + scores['cross_corr_r']) / n_series
    return total if np.isfinite(total) else np.inf


def evaluate_model(real, generated, acf_lags=32):
    """
    Scores plus the statistics behind them, for plotting.

    Returns
    -------
    dict
        ``scores`` (see :func:`compute_scores`) and, for the historical series
        (``real_*``) and the generated paths (``gen_*``): ``acf`` and
        ``acf_returns`` with shape (lags, N), ``corr`` and ``corr_returns``
        with shape (N, N), ``kurtosis`` with shape (N,).
    """
    real = np.asarray(real, dtype=float)
    generated = _as_paths(generated)
    real_returns, generated_returns = np.diff(real, axis=0), np.diff(generated, axis=1)
    lags = min(acf_lags, len(real) - 2, generated.shape[1] - 2)
    return {
        'scores': compute_scores(real, generated, acf_lags=acf_lags),
        'real_acf': autocorrelation(real, lags),
        'gen_acf': _mean_acf(generated, lags),
        'real_acf_returns': autocorrelation(real_returns, lags),
        'gen_acf_returns': _mean_acf(generated_returns, lags),
        'real_corr': _correlation(real),
        'gen_corr': _correlation(_pooled(generated)),
        'real_corr_returns': _correlation(real_returns),
        'gen_corr_returns': _correlation(_pooled(generated_returns)),
        'real_kurtosis': stats.kurtosis(real, axis=0),
        'gen_kurtosis': stats.kurtosis(_pooled(generated), axis=0),
    }


def summarize_scores(scores_by_model):
    """Table of scores with one row per model, in the layout of the paper's results table."""
    return pd.DataFrame(scores_by_model).T[SCORE_NAMES + EXTRA_SCORE_NAMES]
