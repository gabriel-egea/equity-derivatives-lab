import itertools
import math

import numpy as np
import pytest

from edlab.formulas.bachelier import bachelier_price
from edlab.formulas.black import black_price, bsm_price
from edlab.vol.implied import implied_vol_bachelier, implied_vol_black, implied_vol_bsm

GRID = list(itertools.product((0.5, 0.8, 1.0, 1.25, 2.0), (1 / 365, 7 / 365, 0.25, 2.0, 10.0),
                              (0.03, 0.15, 0.6, 1.5), ("call", "put")))


@pytest.mark.parametrize("moneyness,T,vol,kind", GRID)
def test_round_trip_black(moneyness, T, vol, kind):
    F, K, df = 100.0, 100.0 * moneyness, 0.97
    otm_kind = "put" if K < F else "call"
    price = black_price(F, K, T, vol, df, otm_kind)
    if price < 1e-280:
        pytest.skip("price underflows double precision")
    iv, it = implied_vol_black(price, F, K, T, df, otm_kind, return_iterations=True)
    assert iv == pytest.approx(vol, rel=1e-9)
    assert it <= 16


def test_deep_otm_short_dated_where_naive_inversion_fails():
    F, K, T = 100.0, 70.0, 7 / 365
    put = black_price(F, K, T, 0.45, kind="put")
    assert 0 < put < 1e-6
    assert implied_vol_black(put, F, K, T, kind="put") == pytest.approx(0.45, rel=1e-10)


def test_itm_and_otm_give_the_same_vol_through_parity():
    F, K, T, df, vol = 100.0, 80.0, 0.5, 0.98, 0.3
    call = black_price(F, K, T, vol, df, "call")
    put = black_price(F, K, T, vol, df, "put")
    assert implied_vol_black(call, F, K, T, df, "call") == pytest.approx(implied_vol_black(put, F, K, T, df, "put"), rel=1e-10)


@pytest.mark.parametrize("price", [-1.0, 0.0, 19.0, 100.0, 150.0, float("nan")])
def test_prices_outside_no_arbitrage_bounds_return_nan(price):
    assert math.isnan(implied_vol_black(price, 100.0, 80.0, 1.0, 1.0, "call"))


def test_bsm_wrapper():
    p = bsm_price(7000, 6500, 0.26, 0.045, 0.21, 0.012, "put")
    assert implied_vol_bsm(p, 7000, 6500, 0.26, 0.045, 0.012, "put") == pytest.approx(0.21, rel=1e-10)


@pytest.mark.parametrize("K", [60.0, 95.0, 100.0, 110.0, 150.0])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_round_trip_bachelier(K, kind):
    p = bachelier_price(100.0, K, 0.75, 18.0, 0.99, kind)
    assert implied_vol_bachelier(p, 100.0, K, 0.75, 0.99, kind) == pytest.approx(18.0, rel=1e-8)


def test_vectorized_use_over_a_smile():
    K = np.linspace(60, 160, 51)
    vols = 0.2 + 0.1 * (np.log(100 / K)) ** 2
    prices = black_price(100.0, K, 0.5, vols, 0.99, "call")
    back = np.array([implied_vol_black(p, 100.0, k, 0.5, 0.99, "call") for p, k in zip(prices, K)])
    assert np.allclose(back, vols, rtol=1e-9)
