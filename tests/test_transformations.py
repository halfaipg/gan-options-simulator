import numpy as np
import pytest

from src.data.data_loader import default_grid, simulate_implied_vols
from src.data.transformations import (DLV_CAP, DLV_FLOOR, black_call, call_prices_to_dlv, check_no_arbitrage,
                                      dlv_to_call_prices, dlv_to_implied_vol, implied_vol_from_call,
                                      implied_vol_to_dlv)

STRIKES, MATURITIES = default_grid()


def random_dlvs(n=200, seed=0):
    return np.exp(np.random.default_rng(seed).normal(np.log(0.25), 0.4, size=(n, len(STRIKES), len(MATURITIES))))


def test_positive_dlvs_give_arbitrage_free_prices():
    calls = dlv_to_call_prices(random_dlvs(), STRIKES, MATURITIES)
    assert check_no_arbitrage(calls, STRIKES, MATURITIES)


def test_dlv_price_round_trip():
    dlvs = random_dlvs()
    recovered = call_prices_to_dlv(dlv_to_call_prices(dlvs, STRIKES, MATURITIES), STRIKES, MATURITIES)
    np.testing.assert_allclose(recovered, dlvs, rtol=1e-8)


def test_dlv_implied_vol_round_trip():
    dlvs = random_dlvs()
    recovered = implied_vol_to_dlv(dlv_to_implied_vol(dlvs, STRIKES, MATURITIES), STRIKES, MATURITIES)
    np.testing.assert_allclose(recovered, dlvs, rtol=1e-6)


@pytest.mark.parametrize("level", [0.1, 0.2, 0.5, 1.0])
def test_smile_surfaces_are_not_capped(level):
    implied_vols = level * (1 + 0.6 * (1 - STRIKES[:, None])) + 0.0 * MATURITIES
    dlvs = implied_vol_to_dlv(implied_vols, STRIKES, MATURITIES)
    assert dlvs.max() < DLV_CAP
    free = dlvs > DLV_FLOOR
    np.testing.assert_allclose(dlv_to_implied_vol(dlvs, STRIKES, MATURITIES)[free], implied_vols[free], atol=1e-4)


def test_arbitrage_is_mapped_to_the_bounds():
    calls = black_call(STRIKES[:, None], MATURITIES, 0.2)
    calls[:, 1] = calls[:, 0] - 1e-3  # calendar arbitrage at the second maturity
    dlvs = call_prices_to_dlv(calls, STRIKES, MATURITIES)
    assert np.all(dlvs[:, 1] == DLV_FLOOR)
    assert not check_no_arbitrage(calls, STRIKES, MATURITIES)


def test_implied_vol_inversion():
    vols = np.random.default_rng(1).uniform(0.15, 0.8, size=(100, len(STRIKES), len(MATURITIES)))
    calls = black_call(STRIKES[:, None], MATURITIES, vols)
    np.testing.assert_allclose(implied_vol_from_call(calls, STRIKES[:, None], MATURITIES), vols, atol=1e-6)


def test_non_uniform_strikes_round_trip():
    strikes = np.array([0.7, 0.85, 0.95, 1.0, 1.03, 1.1, 1.3])
    dlvs = np.exp(np.random.default_rng(2).normal(np.log(0.25), 0.3, size=(50, len(strikes), len(MATURITIES))))
    calls = dlv_to_call_prices(dlvs, strikes, MATURITIES)
    assert check_no_arbitrage(calls, strikes, MATURITIES)
    np.testing.assert_allclose(call_prices_to_dlv(calls, strikes, MATURITIES), dlvs, rtol=1e-8)


def test_invalid_grid_is_rejected():
    with pytest.raises(ValueError):
        dlv_to_call_prices(random_dlvs(1), STRIKES[::-1], MATURITIES)
    with pytest.raises(ValueError):
        dlv_to_call_prices(random_dlvs(1), STRIKES, MATURITIES[::-1])


def test_synthetic_data_is_almost_arbitrage_free():
    implied_vols = simulate_implied_vols(1000, STRIKES, MATURITIES, seed=0)
    dlvs = implied_vol_to_dlv(implied_vols, STRIKES, MATURITIES)
    assert implied_vols.shape == (1000, len(STRIKES), len(MATURITIES))
    assert np.mean((dlvs <= DLV_FLOOR) | (dlvs >= DLV_CAP)) < 0.01
