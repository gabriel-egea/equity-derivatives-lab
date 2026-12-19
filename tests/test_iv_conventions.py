import math

import numpy as np
import pytest

from edlab.formulas.black import black_price, bsm_greeks, bsm_price
from edlab.methods.american import alo_put
from edlab.vol.conventions import (american_implied_vol, atm_strike, de_americanize, delta, log_moneyness, standardized_moneyness,
                                   strike_from_delta)
from edlab.vol.rational import implied_normalized, implied_vol_rational, normalized_call


def test_rational_solver_machine_precision_in_few_iterations():
    rng = np.random.default_rng(0)
    its, errs = [], []
    for _ in range(3000):
        x = -abs(rng.uniform(-6, 6))
        s = math.exp(rng.uniform(math.log(0.005), math.log(5)))
        b = normalized_call(x, s)
        if b < 1e-280:
            continue
        v, it = implied_normalized(b, x)
        its.append(it)
        errs.append(abs(v - s) / s)
    assert max(errs) < 1e-12
    assert np.mean(np.array(its) <= 3) > 0.95


@pytest.mark.parametrize("kind", ["call", "put"])
def test_rational_solver_on_prices(kind):
    for K, vol in ((50.0, 0.8), (90.0, 0.05), (90.0, 0.2), (100.0, 0.05), (100.0, 0.8), (110.0, 0.2), (200.0, 0.2), (200.0, 0.8), (150.0, 0.05)):
        if True:
            p = float(black_price(100.0, K, 0.5, vol, 0.98, kind))
            intrinsic = max(0.98 * ((100.0 - K) if kind == "call" else (K - 100.0)), 0.0)
            if p - intrinsic < 1e-4 * p:
                continue
            assert implied_vol_rational(p, 100.0, K, 0.5, 0.98, kind) == pytest.approx(vol, rel=1e-10)


def test_normalized_call_accuracy_and_bounds():
    assert normalized_call(-1.0, 0.0) == 0.0
    assert normalized_call(1.0, 0.0) == pytest.approx(math.exp(0.5) - math.exp(-0.5))
    p = float(black_price(100.0, 150.0, 1.0, 0.2))
    assert normalized_call(math.log(100 / 150), 0.2) * math.sqrt(100 * 150) == pytest.approx(p, rel=1e-12)
    assert normalized_call(-10.0, 0.3) > 0
    assert math.isnan(implied_normalized(2.0, -1.0)[0])


def test_moneyness_and_deltas():
    assert log_moneyness(110.0, 100.0) == pytest.approx(math.log(1.1))
    assert standardized_moneyness(110.0, 100.0, 0.2, 0.25) == pytest.approx(math.log(1.1) / 0.1)
    S, K, T, r, q, v = 100.0, 105.0, 0.5, 0.04, 0.02, 0.25
    g = bsm_greeks(S, K, T, r, v, q, "call")
    assert delta(S, K, T, r, q, v, "call", "spot") == pytest.approx(g["delta"])
    assert delta(S, K, T, r, q, v, "put", "spot") == pytest.approx(bsm_greeks(S, K, T, r, v, q, "put")["delta"])
    c = float(bsm_price(S, K, T, r, v, q))
    assert delta(S, K, T, r, q, v, "call", "spot-pa") == pytest.approx(g["delta"] - c / S)
    assert delta(S, K, T, r, q, v, "call", "forward") - delta(S, K, T, r, q, v, "put", "forward") == pytest.approx(1.0)
    with pytest.raises(ValueError):
        delta(S, K, T, r, q, v, "call", "xyz")


def test_strike_from_delta_round_trips():
    S, T, r, q = 100.0, 0.5, 0.04, 0.02
    smile = lambda K: max(0.2 - 0.2 * math.log(K / 100.0), 0.05)
    for conv in ("spot", "forward", "forward-pa", "spot-pa"):
        for kind, d in (("call", 0.25), ("put", -0.25)):
            K = strike_from_delta(d, S, T, r, q, smile, kind, conv)
            assert delta(S, K, T, r, q, smile(K), kind, conv) == pytest.approx(d, abs=1e-10)
    kf = strike_from_delta(0.25, S, T, r, q, lambda K: 0.2, "call", "forward")
    kp = strike_from_delta(0.25, S, T, r, q, lambda K: 0.2, "call", "forward-pa")
    assert kp < kf


def test_atm_definitions():
    S, T, r, q, v = 100.0, 1.0, 0.04, 0.01, 0.2
    F = S * math.exp((r - q) * T)
    flat = lambda K: v
    assert atm_strike(S, T, r, q, flat, "spot") == S
    assert atm_strike(S, T, r, q, flat, "forward") == pytest.approx(F)
    dns = atm_strike(S, T, r, q, flat, "dns")
    assert dns == pytest.approx(F * math.exp(0.5 * v * v * T))
    g = bsm_greeks(S, dns, T, r, v, q, "call")["delta"] + bsm_greeks(S, dns, T, r, v, q, "put")["delta"]
    assert abs(g) < 1e-10
    assert atm_strike(S, T, r, q, flat, "dns-pa") == pytest.approx(F * math.exp(-0.5 * v * v * T))


def test_de_americanization():
    S, K, T, r, q, vol = 100.0, 110.0, 1.0, 0.05, 0.0, 0.25
    am = alo_put(S, K, T, r, vol, q)[0]
    v, eu = de_americanize(am, S, K, T, r, q)
    assert v == pytest.approx(vol, abs=1e-6)
    assert eu == pytest.approx(float(bsm_price(S, K, T, r, vol, q, "put")), abs=1e-5)
    naive = implied_vol_rational(am, S * math.exp(r * T), K, T, math.exp(-r * T), "put")
    assert naive > vol + 0.01
    assert math.isnan(american_implied_vol(10.0, S, K, T, r, q))


def test_premium_adjusted_forward_delta_identity_and_itm_normalized_call():
    S, K, T, r, q, v = 100.0, 95.0, 0.75, 0.03, 0.01, 0.3
    F, df = S * math.exp((r - q) * T), math.exp(-r * T)
    c = float(bsm_price(S, K, T, r, v, q))
    assert delta(S, K, T, r, q, v, "call", "forward-pa") == pytest.approx(delta(S, K, T, r, q, v, "call", "forward") - c / (df * F))
    p = float(black_price(120.0, 100.0, 0.5, 0.3))
    assert normalized_call(math.log(1.2), 0.3 * math.sqrt(0.5)) * math.sqrt(120.0 * 100.0) == pytest.approx(p, rel=1e-12)
