import numpy as np
import pytest

from src.data.data_loader import (default_grid, load_implied_vol_history, simulate_implied_vols,
                                  surface_from_quotes)
from src.data.transformations import DLV_CAP, DLV_FLOOR, black_call, implied_vol_to_dlv


@pytest.mark.parametrize("dynamics", ['jump', 'linear'])
def test_synthetic_history_is_arbitrage_free(dynamics):
    strikes, maturities = default_grid()
    implied_vols = simulate_implied_vols(2257, strikes, maturities, seed=42, dynamics=dynamics)
    assert implied_vols.shape == (2257, 8, 4)
    dlvs = implied_vol_to_dlv(implied_vols, strikes, maturities)
    clipped = np.mean((dlvs <= DLV_FLOOR) | (dlvs >= DLV_CAP))
    assert clipped == 0 if dynamics == 'jump' else clipped < 0.01
    np.testing.assert_array_equal(implied_vols,
                                  simulate_implied_vols(2257, strikes, maturities, seed=42, dynamics=dynamics))


def test_jump_dynamics_have_heavy_tailed_changes():
    strikes, maturities = default_grid()
    kurtosis = {}
    for dynamics in ('jump', 'linear'):
        changes = np.diff(np.log(simulate_implied_vols(5000, strikes, maturities, seed=0, dynamics=dynamics)[:, 4, 0]))
        kurtosis[dynamics] = np.mean(changes ** 4) / np.mean(changes ** 2) ** 2
    assert kurtosis['jump'] > 2 * kurtosis['linear']


def test_load_implied_vol_history(tmp_path):
    strikes, maturities = default_grid()
    implied_vols = simulate_implied_vols(50, strikes, maturities, seed=0)
    path = tmp_path / 'history.npz'
    np.savez(path, implied_vols=implied_vols, strikes=strikes, maturities=maturities)
    loaded = load_implied_vol_history(path)
    for a, b in zip(loaded, (implied_vols, strikes, maturities)):
        np.testing.assert_array_equal(a, b)

    np.savez(path, implied_vols=implied_vols[:, :-1], strikes=strikes, maturities=maturities)
    with pytest.raises(ValueError, match="shape"):
        load_implied_vol_history(path)
    implied_vols[3, 2, 1] = np.nan
    np.savez(path, implied_vols=implied_vols, strikes=strikes, maturities=maturities)
    with pytest.raises(ValueError, match="finite"):
        load_implied_vol_history(path)


def test_surface_from_quotes_recovers_the_surface():
    """Quotes priced from a known smile, with a forward and a discount factor to back out."""
    strikes, maturities = default_grid()
    spot, rate = 500.0, 0.04

    def smile(k, expiry):
        return 0.2 - 0.3 * (k - 1.0) + 0.02 * np.sqrt(expiry)

    quotes = {}
    for expiry in [0.05, 0.1, 0.2, 0.3, 0.6]:
        discount, forward = np.exp(-rate * expiry), spot * np.exp(rate * expiry)
        strike = np.arange(350.0, 651.0, 5.0)
        call = discount * forward * black_call(strike / forward, expiry, smile(strike / forward, expiry))
        put = call - discount * (forward - strike)
        put[3] = np.nan  # a missing quote
        quotes[expiry] = (strike, call, put)

    surface = surface_from_quotes(quotes, strikes, maturities)
    np.testing.assert_allclose(surface, smile(strikes[:, None], maturities[None, :]), atol=2e-3)

    with pytest.raises(ValueError, match="maturity grid"):
        surface_from_quotes({0.2: quotes[0.2], 0.3: quotes[0.3]}, strikes, maturities)
