import itertools

import numpy as np
import pytest

from edlab.formulas.bachelier import bachelier_greeks, bachelier_price
from edlab.formulas.black import black_price, bsm_forward, bsm_greeks, bsm_price
from edlab.methods import analytic
from edlab.models.black_scholes import BlackScholesModel
from edlab.products.vanilla import EuropeanOption

GRID = list(itertools.product((80.0, 100.0, 125.0), (90.0, 100.0, 110.0), (0.05, 1.0, 4.0),
                              (0.0, 0.04), (0.1, 0.45), (0.0, 0.03)))


def test_reference_prices():
    assert bsm_price(100, 100, 1, 0.05, 0.2) == pytest.approx(10.450584, abs=1e-6)
    assert bsm_price(100, 100, 1, 0.05, 0.2, kind="put") == pytest.approx(5.573526, abs=1e-6)
    assert bsm_price(42, 40, 0.5, 0.1, 0.2) == pytest.approx(4.7594, abs=1e-4)
    assert bsm_price(42, 40, 0.5, 0.1, 0.2, kind="put") == pytest.approx(0.8086, abs=1e-4)


@pytest.mark.parametrize("S,K,T,r,vol,q", GRID)
def test_put_call_parity(S, K, T, r, vol, q):
    c = bsm_price(S, K, T, r, vol, q, "call")
    p = bsm_price(S, K, T, r, vol, q, "put")
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-10)


@pytest.mark.parametrize("S,K,T,r,vol,q", GRID)
def test_no_arbitrage_bounds(S, K, T, r, vol, q):
    c = bsm_price(S, K, T, r, vol, q)
    assert max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0) - 1e-12 <= c <= S * np.exp(-q * T) + 1e-12


def test_bsm_is_black_on_the_forward():
    S, K, T, r, q, vol = 100.0, 95.0, 2.0, 0.03, 0.02, 0.3
    assert bsm_price(S, K, T, r, vol, q) == pytest.approx(
        black_price(bsm_forward(S, T, r, q), K, T, vol, np.exp(-r * T)), abs=1e-14)


def test_zero_vol_and_zero_time_give_discounted_intrinsic():
    assert bsm_price(100, 90, 1, 0.05, 0.0) == pytest.approx(100 * np.exp(0.05) * np.exp(-0.05) - 90 * np.exp(-0.05))
    assert bsm_price(100, 110, 1, 0.05, 0.0) == 0.0
    assert bsm_price(100, 90, 0.0, 0.05, 0.2) == pytest.approx(10.0)


def test_vectorized_strikes_match_scalar_calls():
    K = np.linspace(60, 140, 17)
    vec = bsm_price(100, K, 1, 0.05, 0.2)
    assert np.allclose(vec, [bsm_price(100, k, 1, 0.05, 0.2) for k in K], atol=1e-14)


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        bsm_price(100, 100, 1, 0.05, 0.2, kind="straddle")
    with pytest.raises(ValueError):
        EuropeanOption(100, 1, "digital")


def test_price_matches_monte_carlo():
    model = BlackScholesModel(spot=100, rate=0.05, vol=0.25, div=0.02)
    option = EuropeanOption(strike=105, expiry=1.5, kind="call")
    z = np.random.default_rng(0).standard_normal(2_000_000)
    payoffs = model.discount(option.expiry) * option.payoff(model.terminal(option.expiry, z))
    se = payoffs.std() / np.sqrt(z.size)
    assert abs(payoffs.mean() - analytic.price(option, model)) < 3 * se


def test_discounted_terminal_is_a_martingale():
    model = BlackScholesModel(spot=100, rate=0.05, vol=0.3, div=0.02)
    z = np.random.default_rng(1).standard_normal(1_000_000)
    discounted = model.discount(2.0) * model.terminal(2.0, z)
    assert abs(discounted.mean() - 100 * np.exp(-0.04)) < 3 * discounted.std() / np.sqrt(z.size)


BUMPS = {"S": 1e-3, "K": 1e-3, "T": 1e-5, "r": 1e-5, "vol": 1e-5, "q": 1e-5}
CHECKS = [
    ("delta", "price", "S", 1), ("gamma", "delta", "S", 1), ("speed", "gamma", "S", 1),
    ("vega", "price", "vol", 1), ("volga", "vega", "vol", 1), ("ultima", "volga", "vol", 1),
    ("vanna", "delta", "vol", 1), ("zomma", "gamma", "vol", 1),
    ("theta", "price", "T", -1), ("charm", "delta", "T", -1), ("color", "gamma", "T", -1),
    ("rho", "price", "r", 1), ("epsilon", "price", "q", 1),
    ("dual_delta", "price", "K", 1), ("dual_gamma", "dual_delta", "K", 1),
]


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("greek,base,var,sign", CHECKS)
@pytest.mark.parametrize("point", [(100, 100, 1.0, 0.05, 0.2, 0.0), (90, 105, 0.4, 0.02, 0.35, 0.03),
                                   (120, 100, 2.5, 0.01, 0.15, 0.01)])
def test_each_greek_is_the_derivative_of_the_one_below(kind, greek, base, var, sign, point):
    args = dict(zip(("S", "K", "T", "r", "vol", "q"), point))
    h = BUMPS[var]

    def f(shift):
        a = dict(args)
        a[var] += shift
        return bsm_greeks(a["S"], a["K"], a["T"], a["r"], a["vol"], a["q"], kind)[base]

    fd = sign * (f(h) - f(-h)) / (2 * h)
    assert bsm_greeks(*point, kind=kind)[greek] == pytest.approx(fd, rel=1e-5, abs=1e-7)


def test_object_layer_matches_formulas():
    model = BlackScholesModel(spot=100, rate=0.05, vol=0.2)
    option = EuropeanOption(100, 1.0, "put")
    assert analytic.price(option, model) == bsm_price(100, 100, 1.0, 0.05, 0.2, kind="put")
    assert analytic.greeks(option, model)["delta"] == bsm_greeks(100, 100, 1.0, 0.05, 0.2, kind="put")["delta"]


def test_bachelier_atm_closed_form():
    assert bachelier_price(100, 100, 0.5, 20.0, 0.98) == pytest.approx(0.98 * 20.0 * np.sqrt(0.5 / (2 * np.pi)), rel=1e-12)


@pytest.mark.parametrize("F,K", [(100, 80), (100, 100), (100, 130), (2.0, -1.0)])
def test_bachelier_put_call_parity_including_negative_strikes(F, K):
    c = bachelier_price(F, K, 1.0, 15.0, 0.97, "call")
    p = bachelier_price(F, K, 1.0, 15.0, 0.97, "put")
    assert c - p == pytest.approx(0.97 * (F - K), abs=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_bachelier_greeks_match_finite_differences(kind):
    F, K, T, nv, df = 100.0, 104.0, 0.75, 18.0, 0.99
    g = bachelier_greeks(F, K, T, nv, df, kind)
    h = 1e-3
    p = lambda f=F, v=nv: bachelier_price(f, K, T, v, df, kind)
    assert g["delta"] == pytest.approx((p(F + h) - p(F - h)) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((p(F + h) - 2 * p() + p(F - h)) / h ** 2, rel=1e-4)
    assert g["vega"] == pytest.approx((p(v=nv + h) - p(v=nv - h)) / (2 * h), rel=1e-6)


def test_bachelier_matches_black_at_the_money_for_small_total_vol():
    F, T, vol = 100.0, 1 / 52, 0.2
    assert bachelier_price(F, F, T, vol * F) == pytest.approx(black_price(F, F, T, vol), rel=1e-4)
