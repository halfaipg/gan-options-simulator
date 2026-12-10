"""
Option data transformations.

Conversions between the three equivalent representations of a grid of vanilla
option prices used in Wiese et al. (2019): call prices, implied volatilities
and discrete local volatilities (DLVs).

Grid functions work in forward units: strikes are relative (``k = K / F``),
prices are undiscounted and divided by the forward, so the forward is 1 and
rates drop out. Surfaces have shape ``(..., n_strikes, n_maturities)``; any
leading axes (time, path) are handled in a vectorised way.

DLVs follow Buehler & Ryskin (2017) as restated in Wiese et al. (2021,
arXiv:2112.06823, section 2.1): for relative strikes ``k_1 < ... < k_n`` and
maturities ``0 = t_0 < t_1 < ... < t_m``

    sigma[i, j] = sqrt(2 * theta[i, j] / (gamma[i, j] * k_i**2 * (t_j - t_{j-1})))

where ``theta`` is the calendar spread ``C[i, j] - C[i, j-1]`` and ``gamma``
the three-point second difference of ``C[., j]`` in strike (the butterfly).
This is one implicit finite-difference step of the forward (Dupire) equation,
so a positive DLV grid maps back to an arbitrage-free call surface by solving
one tridiagonal system per maturity, with ``C[i, 0] = max(1 - k_i, 0)``.

The second difference at the first and last strike needs a boundary strike on
each side where the price is known: ``C = 1 - k`` below and ``C = 0`` above.
The defaults (strike 0, where this is exact, and a far out-of-the-money strike)
make every arbitrage-free surface map to finite positive DLVs; boundaries close
to the grid would ignore the time value there and produce spurious butterfly
arbitrage at high volatility. The price is that the DLVs at the two edge
strikes are on a different scale from the interior ones.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import norm

DLV_FLOOR = 0.01  # floor used in the paper (appendix B)
DLV_CAP = 10.0
BOUNDARY_STRIKES = (0.0, 3.0)


# ---------------------------------------------------------------------------
# Black-Scholes in spot terms (single options, used for raw market quotes)
# ---------------------------------------------------------------------------

def bs_price(S, K, T, r, sigma, option_type='call'):
    """Black-Scholes price of a European call or put on a non-dividend-paying asset."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def implied_volatility(price, S, K, T, r, option_type='call', tol=1e-8, max_iterations=1000):
    """
    Implied volatility of a single option by Brent's method.

    Returns ``nan`` when the price is outside the range attainable with a
    volatility in [0.001, 5], e.g. below intrinsic value.
    """
    if not price > 0:
        return np.nan
    try:
        return brentq(lambda sigma: bs_price(S, K, T, r, sigma, option_type) - price,
                      1e-3, 5.0, xtol=tol, maxiter=max_iterations)
    except ValueError:
        return np.nan


def implied_vol_surface(option_prices, S, K_grid, T_grid, r, option_types):
    """Implied volatilities for a ``(n_strikes, n_maturities)`` grid of quotes."""
    implied_vols = np.empty((len(K_grid), len(T_grid)))
    for i, K in enumerate(K_grid):
        for j, T in enumerate(T_grid):
            implied_vols[i, j] = implied_volatility(option_prices[i, j], S, K, T, r, option_types[i, j])
    return implied_vols


# ---------------------------------------------------------------------------
# Forward-normalised, vectorised grid functions
# ---------------------------------------------------------------------------

def _grid(strikes, maturities, boundary_strikes):
    """
    Validate the grid. Returns strikes, maturities, maturity steps, the lower
    boundary price and the weights of the three-point second difference
    ``gamma_i = w_down_i * C[i-1] - (w_down_i + w_up_i) * C[i] + w_up_i * C[i+1]``.
    """
    k = np.asarray(strikes, dtype=float)
    t = np.asarray(maturities, dtype=float)
    if k.ndim != 1 or len(k) < 2 or t.ndim != 1 or len(t) < 1:
        raise ValueError("strikes and maturities must be 1-d, with at least two strikes")
    lower, upper = boundary_strikes
    nodes = np.concatenate([[lower], k, [upper]])
    h = np.diff(nodes)
    if lower < 0 or np.any(h <= 0):
        raise ValueError("need 0 <= lower boundary < increasing strikes < upper boundary")
    if not lower < 1 < upper:
        raise ValueError("the boundary strikes must bracket 1 (the forward)")
    dt = np.diff(t, prepend=0.0)
    if np.any(dt <= 0):
        raise ValueError("maturities must be positive and strictly increasing")
    w_down = 2.0 / (h[:-1] * (h[:-1] + h[1:]))
    w_up = 2.0 / (h[1:] * (h[:-1] + h[1:]))
    return k, t, dt, 1.0 - lower, w_down, w_up


def _time_value(k, tau, sigma):
    """Black time value (price minus intrinsic) with forward 1, computed on the OTM side."""
    s = sigma * np.sqrt(tau)
    d1 = -np.log(k) / s + 0.5 * s
    call = ndtr(d1) - k * ndtr(d1 - s)
    put = k * ndtr(s - d1) - ndtr(-d1)
    return np.where(k >= 1.0, call, put)


def black_call(k, tau, sigma):
    """Undiscounted call price in forward units for relative strike ``k``."""
    return np.maximum(1.0 - k, 0.0) + _time_value(k, tau, sigma)


def implied_vol_from_call(call, k, tau, vol_min=1e-4, vol_max=5.0, n_iter=50):
    """
    Vectorised implied volatility from forward-normalised call prices.

    Bisection on the out-of-the-money time value, which keeps deep in-the-money
    strikes well conditioned. Prices outside the attainable range are clipped
    to ``vol_min`` / ``vol_max``.
    """
    call, k, tau = np.broadcast_arrays(np.asarray(call, dtype=float), k, tau)
    target = call - np.maximum(1.0 - k, 0.0)
    lo = np.full(call.shape, vol_min)
    hi = np.full(call.shape, vol_max)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        below = _time_value(k, tau, mid) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def call_prices_to_dlv(calls, strikes, maturities, floor=DLV_FLOOR, cap=DLV_CAP,
                       boundary_strikes=BOUNDARY_STRIKES):
    """
    Discrete local volatilities from forward-normalised call prices.

    Parameters
    ----------
    calls : ndarray, shape (..., n_strikes, n_maturities)
    strikes : relative strikes K/F, increasing
    maturities : maturities in years, increasing
    floor, cap : bounds applied to the DLVs. Calendar or butterfly arbitrage in
        the input shows up as a non-positive spread and is mapped to the
        nearest bound.
    boundary_strikes : (lower, upper) strikes at which the call price is taken
        to be ``1 - lower`` and ``0``.

    Returns
    -------
    ndarray of the same shape, with values in [floor, cap].
    """
    k, _, dt, lower_price, w_down, w_up = _grid(strikes, maturities, boundary_strikes)
    calls = np.asarray(calls, dtype=float)
    intrinsic = np.maximum(1.0 - k, 0.0)[:, None]

    theta = np.diff(calls, axis=-1, prepend=np.broadcast_to(intrinsic, calls.shape[:-1] + (1,)))
    lower = np.full(calls.shape[:-2] + (1, calls.shape[-1]), lower_price)
    padded = np.concatenate([lower, calls, np.zeros_like(lower)], axis=-2)
    gamma = (w_down[:, None] * padded[..., :-2, :] - (w_down + w_up)[:, None] * padded[..., 1:-1, :]
             + w_up[:, None] * padded[..., 2:, :])

    with np.errstate(divide='ignore', invalid='ignore'):
        variance = 2.0 * theta / (gamma * k[:, None] ** 2 * dt)
    variance = np.where(gamma > 0, variance, np.where(theta > 0, np.inf, 0.0))
    return np.sqrt(np.clip(variance, floor ** 2, cap ** 2))


def dlv_to_call_prices(dlvs, strikes, maturities, boundary_strikes=BOUNDARY_STRIKES):
    """
    Forward-normalised call prices from discrete local volatilities.

    Exact inverse of :func:`call_prices_to_dlv` for surfaces whose DLVs were not
    floored or capped. Any positive DLV grid yields an arbitrage-free surface.
    """
    k, _, dt, lower_price, w_down, w_up = _grid(strikes, maturities, boundary_strikes)
    dlvs = np.asarray(dlvs, dtype=float)
    n = len(k)
    a = 0.5 * dlvs ** 2 * k[:, None] ** 2 * dt  # (..., n_strikes, n_maturities)
    idx = np.arange(n)

    calls = np.empty_like(dlvs)
    previous = np.broadcast_to(np.maximum(1.0 - k, 0.0), dlvs.shape[:-1])
    for j in range(dlvs.shape[-1]):
        a_j = a[..., j]
        system = np.zeros(a_j.shape + (n,))
        system[..., idx, idx] = 1.0 + a_j * (w_down + w_up)
        system[..., idx[1:], idx[:-1]] = -(a_j * w_down)[..., 1:]
        system[..., idx[:-1], idx[1:]] = -(a_j * w_up)[..., :-1]
        rhs = np.array(previous, dtype=float)
        rhs[..., 0] += a_j[..., 0] * w_down[0] * lower_price
        previous = np.linalg.solve(system, rhs[..., None])[..., 0]
        calls[..., j] = previous
    return calls


def implied_vol_to_dlv(implied_vols, strikes, maturities, floor=DLV_FLOOR, cap=DLV_CAP,
                       boundary_strikes=BOUNDARY_STRIKES):
    """Discrete local volatilities from an implied volatility surface."""
    k = np.asarray(strikes, dtype=float)
    t = np.asarray(maturities, dtype=float)
    calls = black_call(k[:, None], t, np.asarray(implied_vols, dtype=float))
    return call_prices_to_dlv(calls, k, t, floor=floor, cap=cap, boundary_strikes=boundary_strikes)


def dlv_to_implied_vol(dlvs, strikes, maturities, boundary_strikes=BOUNDARY_STRIKES):
    """Implied volatility surface from discrete local volatilities."""
    k = np.asarray(strikes, dtype=float)
    t = np.asarray(maturities, dtype=float)
    calls = dlv_to_call_prices(dlvs, k, t, boundary_strikes=boundary_strikes)
    return implied_vol_from_call(calls, k[:, None], t)


def check_no_arbitrage(calls, strikes, maturities, tol=1e-12):
    """
    Check a forward-normalised call surface for static arbitrage on the grid:
    prices within their bounds, non-increasing and convex in strike, and
    non-decreasing in maturity.
    """
    k = np.asarray(strikes, dtype=float)
    calls = np.asarray(calls, dtype=float)
    intrinsic = np.maximum(1.0 - k, 0.0)[:, None]
    slopes = np.diff(calls, axis=-2) / np.diff(k)[:, None]
    bounds = np.all(calls >= intrinsic - tol) and np.all(calls <= 1.0 + tol)
    monotone = np.all(slopes <= tol)
    convex = np.all(np.diff(slopes, axis=-2) >= -tol)
    calendar = np.all(np.diff(calls, axis=-1) >= -tol)
    return bool(bounds and monotone and convex and calendar)


def check_dlv_no_arbitrage(dlvs):
    """For DLVs the no-arbitrage condition is strict positivity."""
    return bool(np.all(np.asarray(dlvs) > 0))
