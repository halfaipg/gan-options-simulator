"""
Option data: the synthetic history, a loader for histories on file and a
one-day snapshot of listed quotes.
"""

import numpy as np

from .transformations import implied_vol_from_call, implied_vol_to_dlv

# Grid used in Wiese et al. (2019): relative strikes and maturities in business days
PAPER_STRIKES = np.array([0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15])
PAPER_MATURITY_DAYS = np.array([20, 40, 60, 120])
DAYS_PER_YEAR = 252


def default_grid(n_strikes=8, n_maturities=4):
    """Relative strikes and maturities (in years); the paper's grid for the default sizes."""
    strikes = PAPER_STRIKES if n_strikes == 8 else np.linspace(0.80, 1.15, n_strikes)
    days = PAPER_MATURITY_DAYS if n_maturities == 4 else np.linspace(20, 120, n_maturities)
    return np.array(strikes, dtype=float), np.asarray(days, dtype=float) / DAYS_PER_YEAR


def _ar1(innovations, phi, mean=0.0):
    """AR(1) path around a (possibly time-varying) mean, started at the mean."""
    mean = np.broadcast_to(mean, innovations.shape)
    path = np.empty_like(innovations)
    level = mean[0]
    for i in range(len(innovations)):
        level = mean[i] + phi * (level - mean[i]) + innovations[i]
        path[i] = level
    return path


def _regimes(rng, n_samples, enter=0.006, leave=0.03):
    """Two-state Markov chain (False = calm, True = stressed), started calm."""
    stressed = np.zeros(n_samples, dtype=bool)
    switch = rng.random(n_samples)
    for i in range(1, n_samples):
        stressed[i] = switch[i] > leave if stressed[i - 1] else switch[i] < enter
    return stressed


def _linear_factors(rng, n_samples):
    """Level, skew and term-structure factors with (conditionally) linear-Gaussian dynamics."""
    stressed = _regimes(rng, n_samples)
    noise = rng.standard_normal((3, n_samples))
    level = _ar1(0.035 * np.where(stressed, 2.5, 1.0) * noise[0], 0.97, np.where(stressed, 0.5, -0.1))
    return level, _ar1(0.02 * noise[1], 0.95), _ar1(0.015 * noise[2], 0.98)


def _jump_factors(rng, n_samples):
    """
    Level, skew and term-structure factors with the non-linear features of
    volatility markets that a linear-Gaussian model cannot produce:

    * the level spikes in upward jumps and decays slowly (asymmetric paths,
      skewed and heavy-tailed daily changes),
    * its daily changes are Student-t distributed and larger when the level is
      high (volatility of volatility clusters),
    * the skew steepens when the level rises, more than it flattens when the
      level falls (leverage effect),
    * the term structure inverts in stress.
    """
    stressed = _regimes(rng, n_samples, enter=0.004, leave=0.012)
    target = np.where(stressed, 0.4, -0.1)
    shocks = rng.standard_t(4, size=n_samples) / np.sqrt(2.0)  # unit variance
    jumps = (rng.random(n_samples) < 0.012) * rng.exponential(0.15, size=n_samples)

    level = np.empty(n_samples)
    current = target[0]
    for i in range(n_samples):
        excess = current - target[i]
        vol_of_vol = 0.03 * np.exp(np.clip(1.2 * excess, -0.5, 1.0))
        current = target[i] + 0.95 * excess + vol_of_vol * shocks[i] + jumps[i]
        current = min(current, 0.9)
        level[i] = current

    change = np.diff(level, prepend=level[0])
    leverage = np.where(change > 0, 0.25, 0.1) * change
    skew = _ar1(0.015 * rng.standard_normal(n_samples) + leverage, 0.95)
    term = _ar1(0.012 * rng.standard_normal(n_samples), 0.98) - 0.06 * np.maximum(level - 0.2, 0.0)
    return level, skew, term


def simulate_implied_vols(n_samples, strikes, maturities, base_volatility=0.2, seed=None, dynamics='jump'):
    """
    Simulate a daily time series of implied volatility surfaces.

    A stand-in for historical data: the log-implied volatilities are driven by
    a level, a skew and a term-structure factor plus a small amount of
    idiosyncratic noise, which gives the strong but imperfect cross-correlations
    and the persistence the paper highlights.

    Parameters
    ----------
    dynamics : {'jump', 'linear'}
        'jump' (default) uses :func:`_jump_factors`: regime switching, jumps,
        heavy tails, level-dependent volatility of volatility and a leverage
        effect. 'linear' uses regime-switching AR(1) factors with Gaussian
        noise, which a VAR reproduces almost perfectly; useful as a sanity check.

    Returns
    -------
    ndarray, shape (n_samples, n_strikes, n_maturities)
    """
    if dynamics not in ('jump', 'linear'):
        raise ValueError(f"Unknown dynamics '{dynamics}', expected 'jump' or 'linear'")
    rng = np.random.default_rng(seed)
    k = np.asarray(strikes, dtype=float)[:, None]
    tau = np.asarray(maturities, dtype=float)[None, :]
    short = (tau.min() / tau) ** 0.3  # short maturities react more

    base = base_volatility * (1.0 - 0.9 * (k - 1.0) * short + 2.0 * (k - 1.0) ** 2)
    level, skew, term = (_jump_factors if dynamics == 'jump' else _linear_factors)(rng, n_samples)
    noise_scale = 0.004 * (np.exp(0.5 * level) if dynamics == 'jump' else np.ones(n_samples))
    idiosyncratic = _ar1(noise_scale[:, None, None] * rng.standard_normal((n_samples,) + base.shape), 0.5)

    log_iv = (np.log(base)
              + level[:, None, None] * short
              + skew[:, None, None] * 4.0 * (1.0 - k) * short
              + term[:, None, None] * np.log(tau / tau.mean())
              + idiosyncratic)
    return np.exp(log_iv)


def load_implied_vol_history(path):
    """
    Load a history of implied volatility surfaces from an ``.npz`` file with

    * ``implied_vols``: shape (n_days, n_strikes, n_maturities), in decimals,
    * ``strikes``: relative strikes K / F, increasing,
    * ``maturities``: maturities in years, increasing.

    Returns
    -------
    tuple
        (implied_vols, strikes, maturities)
    """
    with np.load(path) as data:
        missing = {'implied_vols', 'strikes', 'maturities'} - set(data.files)
        if missing:
            raise ValueError(f"{path} is missing the arrays: {', '.join(sorted(missing))}")
        implied_vols = np.asarray(data['implied_vols'], dtype=float)
        strikes = np.asarray(data['strikes'], dtype=float)
        maturities = np.asarray(data['maturities'], dtype=float)
    if implied_vols.shape[1:] != (len(strikes), len(maturities)):
        raise ValueError(f"implied_vols has shape {implied_vols.shape}, expected "
                         f"(n_days, {len(strikes)}, {len(maturities)})")
    if not np.all(np.isfinite(implied_vols)) or np.any(implied_vols <= 0):
        raise ValueError("implied_vols must be finite and positive; fill or drop missing quotes first")
    if np.any(np.diff(strikes) <= 0) or np.any(np.diff(maturities) <= 0) or maturities[0] <= 0:
        raise ValueError("strikes and maturities must be increasing, and maturities positive")
    return implied_vols, strikes, maturities


def surface_from_quotes(quotes, strikes=PAPER_STRIKES, maturities=PAPER_MATURITY_DAYS / DAYS_PER_YEAR):
    """
    Implied volatility surface on a grid of relative strikes and maturities
    from one day of listed option quotes.

    For each expiry the forward and the discount factor are taken from put-call
    parity (a regression of call minus put on strike around the money), implied
    volatilities are computed from out-of-the-money quotes and interpolated in
    strike. Total variance is then interpolated linearly in maturity.

    Parameters
    ----------
    quotes : dict
        Maps the time to expiry in years to a tuple ``(strike, call, put)`` of
        equally long arrays of absolute strikes and prices (nan where there is
        no quote).
    strikes : array-like
        Relative strikes K / F of the output grid.
    maturities : array-like
        Maturities in years of the output grid.

    Returns
    -------
    ndarray, shape (len(strikes), len(maturities))
    """
    strikes, maturities = np.asarray(strikes, dtype=float), np.asarray(maturities, dtype=float)
    expiries, smiles = [], []
    for expiry in sorted(quotes):
        strike, call, put = (np.asarray(x, dtype=float) for x in quotes[expiry])
        both = np.isfinite(call) & np.isfinite(put)
        if both.sum() < 3:
            continue
        atm = strike[both][np.argmin(np.abs(call[both] - put[both]))]
        near = both & (np.abs(strike / atm - 1.0) <= 0.1)
        if near.sum() < 3:
            continue
        slope, intercept = np.polyfit(strike[near], (call - put)[near], 1)  # C - P = D * (F - K)
        discount, forward = -slope, -intercept / slope
        if not (0.5 < discount < 1.5 and forward > 0):
            continue

        k = strike / forward
        normalised = np.where(k >= 1.0, call, put + discount * (forward - strike)) / (discount * forward)
        time_value = normalised - np.maximum(1.0 - k, 0.0)
        vols = implied_vol_from_call(normalised, k, expiry)
        valid = np.isfinite(vols) & (time_value > 0) & (vols > 2e-4) & (vols < 4.9)
        if valid.sum() < 2 or k[valid].min() > strikes[0] or k[valid].max() < strikes[-1]:
            continue  # the quotes do not cover the strike grid
        order = np.argsort(k[valid])
        expiries.append(expiry)
        smiles.append(np.interp(strikes, k[valid][order], vols[valid][order]))

    expiries, smiles = np.array(expiries), np.array(smiles)
    if len(expiries) < 2 or expiries[0] > maturities[0] or expiries[-1] < maturities[-1]:
        raise ValueError("the usable expiries do not cover the maturity grid "
                         f"(have {np.round(expiries, 3).tolist()} years)")
    total_variance = smiles ** 2 * expiries[:, None]
    surface = np.stack([np.interp(maturities, expiries, total_variance[:, i]) for i in range(len(strikes))])
    return np.sqrt(surface / maturities)


def fetch_snapshot(symbol, strikes=PAPER_STRIKES, maturities=PAPER_MATURITY_DAYS / DAYS_PER_YEAR):
    """
    Today's implied volatility and DLV surface for ``symbol`` from the option
    chain on Yahoo Finance (needs the optional ``yfinance`` package).

    This is one surface, not a history: free sources do not provide the daily
    history of option prices that training needs. It shows the transformation
    on market data; use ``--data_file`` to train on a history of your own.

    Returns
    -------
    tuple
        (implied_vols, dlvs, strikes, maturities), surfaces of shape
        (len(strikes), len(maturities))
    """
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    today = np.datetime64('today')
    quotes = {}
    for date in ticker.options:
        expiry = np.busday_count(today, np.datetime64(date)) / DAYS_PER_YEAR
        if not 0.5 * maturities[0] <= expiry <= 2.0 * maturities[-1]:
            continue
        chain = ticker.option_chain(date)
        mids = []
        for side in (chain.calls, chain.puts):
            quoted = (side['bid'] > 0) & (side['ask'] > 0)
            mids.append((0.5 * (side['bid'] + side['ask'])).where(quoted).set_axis(side['strike']))
        call, put = mids[0].align(mids[1])
        quotes[expiry] = (call.index.to_numpy(), call.to_numpy(), put.to_numpy())

    implied_vols = surface_from_quotes(quotes, strikes, maturities)
    return implied_vols, implied_vol_to_dlv(implied_vols, strikes, maturities), np.asarray(strikes), np.asarray(maturities)
