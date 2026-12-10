import numpy as np
from statsmodels.tsa.stattools import acf as statsmodels_acf

from src.evaluation.metrics import EXTRA_SCORE_NAMES, SCORE_NAMES, autocorrelation, compute_scores, epdf_score, evaluate_model
from src.utils.helpers import create_sequences, create_time_windows


def ar1_paths(n_paths, n_steps, n_series=3, phi=0.9, seed=0):
    rng = np.random.default_rng(seed)
    mixing = np.eye(n_series) + 0.5
    x = np.zeros((n_paths, n_steps + 200, n_series))
    for t in range(1, x.shape[1]):
        x[:, t] = phi * x[:, t - 1] + rng.standard_normal((n_paths, n_series)) @ mixing
    return x[:, 200:]


def test_autocorrelation_matches_statsmodels():
    x = ar1_paths(1, 500)[0]
    ours = autocorrelation(x, 10)
    for j in range(x.shape[1]):
        np.testing.assert_allclose(ours[:, j], statsmodels_acf(x[:, j], nlags=10)[1:], atol=1e-10)


def test_scores_are_small_for_the_true_process_and_large_otherwise():
    real = ar1_paths(1, 2000, seed=1)[0]
    same = compute_scores(real, ar1_paths(20, 2000, seed=2))
    noise = compute_scores(real, np.random.default_rng(3).standard_normal((20, 2000, 3)))
    assert list(same) == SCORE_NAMES + EXTRA_SCORE_NAMES
    for name in ['epdf', 'acf_x', 'acf_r', 'cross_corr_x', 'cross_corr_r']:
        assert same[name] < 0.5 * noise[name], name


def test_epdf_score_bounds():
    real = np.random.default_rng(0).standard_normal((1000, 2))
    assert epdf_score(real, real) < 1e-12
    assert abs(epdf_score(real, real + 100.0) - 2.0 * (1 - 1 / 50)) < 1e-12


def test_single_path_is_accepted():
    real = ar1_paths(1, 300)[0]
    results = evaluate_model(real, ar1_paths(1, 300, seed=5)[0])
    assert results['gen_acf'].shape == results['real_acf'].shape == (32, 3)
    assert results['gen_corr_returns'].shape == (3, 3)


def test_windows():
    data = np.arange(20).reshape(10, 2)
    windows = create_time_windows(data, 4)
    assert windows.shape == (7, 4, 2)
    np.testing.assert_array_equal(windows[2], data[2:6])
    X, y = create_sequences(data, 3)
    assert X.shape == (7, 3, 2) and y.shape == (7, 1, 2)
    np.testing.assert_array_equal(y[0, 0], data[3])
