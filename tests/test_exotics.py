import math

import numpy as np
import pytest

from edlab.formulas.black import black_price, bsm_price
from edlab.formulas.exotics import (arithmetic_asian_levy, asset_or_nothing, barone_adesi_whaley, basket_moment_matching,
                                    bjerksund_stensland_2002, cash_or_nothing, cev_call, chooser, compound, displaced_diffusion,
                                    double_barrier_call, gap_option, geometric_asian, kirk_spread, lookback_floating, margrabe,
                                    no_touch, one_touch, power_option, quanto, touch_probability)
from edlab.methods.pde import black_scholes_pde

RNG = np.random.default_rng(42)


def bridge_extremes(S, T, r, q, v, n, steps):
    dt = T / steps
    x = np.full(n, math.log(S))
    mn, mx = x.copy(), x.copy()
    for _ in range(steps):
        x1 = x + (r - q - 0.5 * v * v) * dt + v * math.sqrt(dt) * RNG.standard_normal(n)
        d = x1 - x
        mn = np.minimum(mn, 0.5 * (x + x1 - np.sqrt(d * d - 2 * v * v * dt * np.log(RNG.random(n)))))
        mx = np.maximum(mx, 0.5 * (x + x1 + np.sqrt(d * d - 2 * v * v * dt * np.log(RNG.random(n)))))
        x = x1
    return np.exp(x), np.exp(mn), np.exp(mx)


def test_digitals_decompose_the_vanilla_and_equal_strike_derivative():
    S, K, T, r, v, q = 100.0, 105.0, 0.5, 0.03, 0.25, 0.01
    assert asset_or_nothing(S, K, T, r, v, q) - K * cash_or_nothing(S, K, T, r, v, q) == pytest.approx(float(bsm_price(S, K, T, r, v, q)))
    h = 1e-3
    fd = -(bsm_price(S, K + h, T, r, v, q) - bsm_price(S, K - h, T, r, v, q)) / (2 * h)
    assert cash_or_nothing(S, K, T, r, v, q) == pytest.approx(fd, abs=1e-7)
    assert cash_or_nothing(S, K, T, r, v, q) + cash_or_nothing(S, K, T, r, v, q, "put") == pytest.approx(math.exp(-r * T))
    assert cash_or_nothing(100.0, 80.0, 0.75, 0.06, 0.35, 0.06, "put", 10.0) == pytest.approx(2.6710, abs=1e-4)


def test_gap_and_power():
    assert gap_option(100.0, 100.0, 100.0, 1.0, 0.05, 0.2) == pytest.approx(float(bsm_price(100.0, 100.0, 1.0, 0.05, 0.2)))
    assert gap_option(50.0, 50.0, 57.0, 0.5, 0.09, 0.2) == pytest.approx(-0.0053, abs=1e-4)
    assert power_option(100.0, 100.0, 1.0, 0.05, 0.2, 1.0) == pytest.approx(float(bsm_price(100.0, 100.0, 1.0, 0.05, 0.2)))
    z = RNG.standard_normal(1_000_000)
    ST = 10.0 * np.exp((0.05 - 0.045) * 0.5 + 0.3 * math.sqrt(0.5) * z)
    mc = math.exp(-0.05 * 0.5) * np.maximum(ST ** 2 - 110.0, 0).mean()
    assert power_option(10.0, 110.0, 0.5, 0.05, 0.3, 2.0) == pytest.approx(mc, rel=0.01)


def test_margrabe_kirk_quanto():
    assert margrabe(22.0, 20.0, 0.1, 0.2, 0.15, -0.5, 0.06, 0.04) == pytest.approx(2.1251, abs=1e-4)
    assert kirk_spread(110.0, 100.0, 0.0, 0.5, 0.3, 0.2, 0.4) == pytest.approx(margrabe(110.0, 100.0, 0.5, 0.3, 0.2, 0.4), abs=1e-10)
    z1 = RNG.standard_normal(1_000_000)
    z2 = -0.5 * z1 + math.sqrt(0.75) * RNG.standard_normal(1_000_000)
    F1 = 122 * np.exp(-0.02 * 0.1 + 0.2 * math.sqrt(0.1) * z1)
    F2 = 120 * np.exp(-0.02 * 0.1 + 0.2 * math.sqrt(0.1) * z2)
    mc = math.exp(-0.01) * np.maximum(F1 - F2 - 3, 0).mean()
    assert kirk_spread(122.0, 120.0, 3.0, 0.1, 0.2, 0.2, -0.5, math.exp(-0.01)) == pytest.approx(mc, abs=0.03)
    base = quanto(100.0, 100.0, 1.0, 0.03, 0.01, 0.2, 0.1, 0.0)
    assert base == pytest.approx(float(black_price(100.0 * math.exp(0.01), 100.0, 1.0, 0.2, math.exp(-0.03))))
    assert quanto(100.0, 100.0, 1.0, 0.03, 0.01, 0.2, 0.1, 0.5) < base < quanto(100.0, 100.0, 1.0, 0.03, 0.01, 0.2, 0.1, -0.5)


def test_chooser():
    assert chooser(50.0, 50.0, 0.5, 0.25, 0.08, 0.25) == pytest.approx(6.1071, abs=1e-4)
    c, p = float(bsm_price(50.0, 50.0, 0.5, 0.08, 0.25)), float(bsm_price(50.0, 50.0, 0.5, 0.08, 0.25, 0.0, "put"))
    assert chooser(50.0, 50.0, 0.5, 1e-10, 0.08, 0.25) == pytest.approx(max(c, p), abs=1e-6)
    assert chooser(50.0, 50.0, 0.5, 0.5, 0.08, 0.25) == pytest.approx(c + p, abs=1e-10)


def test_compound_options():
    S, K1, K2, T1, T2, r, v, q = 500.0, 50.0, 520.0, 0.25, 0.5, 0.08, 0.35, 0.03
    assert compound(S, K1, K2, T1, T2, r, v, q, "put-on-call") == pytest.approx(21.1965, abs=3e-4)
    z = RNG.standard_normal(500_000)
    z = np.concatenate([z, -z])
    s1 = S * np.exp((r - q - 0.5 * v * v) * T1 + v * math.sqrt(T1) * z)
    inner = bsm_price(s1, K2, T2 - T1, r, v, q)
    mc = math.exp(-r * T1) * np.maximum(inner - K1, 0)
    assert compound(S, K1, K2, T1, T2, r, v, q) == pytest.approx(mc.mean(), abs=4 * mc.std() / math.sqrt(len(mc)))


def test_lookbacks_against_exact_bridge_monte_carlo():
    ST, mn, mx = bridge_extremes(120.0, 0.5, 0.10, 0.04, 0.30, 300_000, 40)
    pay = math.exp(-0.05) * (ST - np.minimum(mn, 100.0))
    assert lookback_floating(120.0, 100.0, 0.5, 0.10, 0.30, 0.04) == pytest.approx(pay.mean(), abs=4 * pay.std() / math.sqrt(len(pay)))
    ST, mn, mx = bridge_extremes(100.0, 0.5, 0.10, 0.04, 0.30, 300_000, 40)
    pay = math.exp(-0.05) * (np.maximum(mx, 100.0) - ST)
    assert lookback_floating(100.0, 100.0, 0.5, 0.10, 0.30, 0.04, "put") == pytest.approx(pay.mean(), abs=4 * pay.std() / math.sqrt(len(pay)))


def test_one_touch_no_touch():
    ST, mn, mx = bridge_extremes(100.0, 0.5, 0.03, 0.01, 0.25, 300_000, 40)
    assert touch_probability(100.0, 85.0, 0.5, 0.03, 0.25, 0.01) == pytest.approx(np.mean(mn <= 85.0), abs=0.005)
    assert touch_probability(100.0, 120.0, 0.5, 0.03, 0.25, 0.01) == pytest.approx(np.mean(mx >= 120.0), abs=0.005)
    assert one_touch(100.0, 85.0, 0.5, 0.03, 0.25, 0.01) + no_touch(100.0, 85.0, 0.5, 0.03, 0.25, 0.01) == pytest.approx(math.exp(-0.015))
    digital = cash_or_nothing(100.0, 85.0, 0.5, 0.03, 0.25, 0.01, "put")
    assert one_touch(100.0, 85.0, 0.5, 0.03, 0.25, 0.01) == pytest.approx(2 * digital, rel=0.15)


def test_double_barrier_matches_pde_and_widens_to_vanilla():
    for L, U, v in ((50.0, 150.0, 0.25), (80.0, 130.0, 0.2), (90.0, 110.0, 0.3)):
        pde = black_scholes_pde(100.0, 100.0, 0.25, 0.1, v, 0.0, "call", barrier=(L, U), barrier_type="double-out", n_space=600, n_time=600).price
        assert double_barrier_call(100.0, 100.0, L, U, 0.25, 0.1, v) == pytest.approx(pde, abs=2e-3)
    assert double_barrier_call(100.0, 100.0, 1.0, 1e4, 0.25, 0.1, 0.25) == pytest.approx(float(bsm_price(100.0, 100.0, 0.25, 0.1, 0.25)), abs=1e-8)


def test_asians():
    assert geometric_asian(80.0, 85.0, 0.25, 0.05, 0.2, -0.03, kind="put") == pytest.approx(4.6922, abs=1e-4)
    assert geometric_asian(100.0, 100.0, 1.0, 0.05, 0.2, n_fixings=10000) == pytest.approx(geometric_asian(100.0, 100.0, 1.0, 0.05, 0.2), abs=1e-3)
    n, T, S, K, r, v = 12, 1.0, 100.0, 100.0, 0.05, 0.3
    dt = T / n
    z = RNG.standard_normal((400_000, n))
    paths = S * np.exp(np.cumsum((r - 0.5 * v * v) * dt + v * math.sqrt(dt) * z, axis=1))
    geo = math.exp(-r * T) * np.maximum(np.exp(np.log(paths).mean(axis=1)) - K, 0)
    ari = math.exp(-r * T) * np.maximum(paths.mean(axis=1) - K, 0)
    assert geometric_asian(S, K, T, r, v, n_fixings=n) == pytest.approx(geo.mean(), abs=4 * geo.std() / math.sqrt(len(geo)))
    cv = ari.mean() - (geo.mean() - geometric_asian(S, K, T, r, v, n_fixings=n))
    assert arithmetic_asian_levy(S, K, T, r, v, n_fixings=n) == pytest.approx(cv, rel=0.01)


def test_basket_moment_matching():
    F = np.array([100.0, 50.0, 80.0])
    w = np.array([0.3, 0.5, 0.2])
    vols = np.array([0.2, 0.3, 0.25])
    corr = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    T = 1.0
    z = RNG.standard_normal((1_000_000, 3)) @ np.linalg.cholesky(corr).T
    ST = F * np.exp(-0.5 * vols ** 2 * T + vols * math.sqrt(T) * z)
    K = float(w @ F)
    mc = np.maximum(ST @ w - K, 0).mean()
    assert basket_moment_matching(F, w, vols, corr, K, T) == pytest.approx(mc, rel=0.02)


def test_displaced_and_cev():
    assert displaced_diffusion(100.0, 90.0, 1.0, 0.2, 0.0) == pytest.approx(float(black_price(100.0, 90.0, 1.0, 0.2)))
    for K in (80.0, 100.0, 120.0):
        pde = black_scholes_pde(100.0, K, 1.0, 0.05, 0.0, 0.0, "call", vol_fn=lambda s, t: 2.0 * s ** -0.5, n_space=800, n_time=400).price
        assert cev_call(100.0, K, 1.0, 0.05, 2.0, 0.5) == pytest.approx(pde, abs=2e-3)
    assert cev_call(100.0, 100.0, 1.0, 0.05, 0.2 * 100 ** 0.001, 0.999) == pytest.approx(float(bsm_price(100.0, 100.0, 1.0, 0.05, 0.2)), abs=0.05)


@pytest.mark.parametrize("S,K,T,r,v,q", [(100, 100, 1, 0.05, 0.2, 0.0), (100, 100, 0.25, 0.08, 0.3, 0.04), (90, 100, 0.5, 0.1, 0.25, 0.0), (110, 100, 3, 0.06, 0.35, 0.02)])
def test_american_approximations_against_pde(S, K, T, r, v, q):
    pde_put = black_scholes_pde(S, K, T, r, v, q, "put", american=True, n_space=600, n_time=600).price
    eu = float(bsm_price(S, K, T, r, v, q, "put"))
    baw = barone_adesi_whaley(S, K, T, r, v, q)
    bs = bjerksund_stensland_2002(S, K, T, r, v, q)
    assert baw > eu and bs > eu
    assert bs <= pde_put + 1e-3
    assert baw == pytest.approx(pde_put, rel=0.025)
    assert bs == pytest.approx(pde_put, rel=0.015)
    pde_call = black_scholes_pde(S, K, T, r, v, q + 0.06, "call", american=True, n_space=600, n_time=600).price
    assert bjerksund_stensland_2002(S, K, T, r, v, q + 0.06, "call") == pytest.approx(pde_call, rel=0.006)
    assert barone_adesi_whaley(S, K, T, r, v, q + 0.06, "call") == pytest.approx(pde_call, rel=0.02)
