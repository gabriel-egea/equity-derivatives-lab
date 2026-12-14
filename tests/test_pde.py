import math

import numpy as np
import pytest

from edlab.formulas.barrier import barrier_price
from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.methods.pde import black_scholes_pde, dupire_forward_pde, sinh_grid
from edlab.methods.trees import binomial

ARGS = (100.0, 100.0, 1.0, 0.05, 0.2, 0.02)


def err(n, **kw):
    return black_scholes_pde(*ARGS, "call", n_space=n, n_time=n, **kw).price - bsm_price(*ARGS[:4], ARGS[4], ARGS[5])


def test_sinh_grid_concentrates_at_strike():
    S = sinh_grid(0.0, 400.0, 100.0, 200)
    h = np.diff(S)
    assert S[0] == 0.0 and S[-1] == 400.0
    assert h[np.searchsorted(S, 100.0)] < 0.25 * h[-1]


def test_crank_nicolson_second_order():
    e = [abs(err(n)) for n in (50, 100, 200)]
    assert e[0] / e[1] > 3.0 and e[1] / e[2] > 3.0
    assert e[2] < 1e-3


def test_implicit_first_order_in_time():
    e = [abs(black_scholes_pde(*ARGS, "call", n_space=800, n_time=n, scheme="implicit").price - bsm_price(*ARGS[:4], ARGS[4], ARGS[5])) for n in (25, 50, 100)]
    assert e[0] / e[1] == pytest.approx(2.0, rel=0.2)
    assert e[1] / e[2] == pytest.approx(2.0, rel=0.2)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_from_grid(kind):
    res = black_scholes_pde(*ARGS, kind, n_space=400, n_time=400)
    g = bsm_greeks(*ARGS[:4], ARGS[4], ARGS[5], kind)
    assert res.price == pytest.approx(bsm_price(*ARGS[:4], ARGS[4], ARGS[5], kind), abs=5e-4)
    assert res.delta == pytest.approx(g["delta"], abs=1e-4)
    assert res.gamma == pytest.approx(g["gamma"], abs=1e-5)
    assert res.theta == pytest.approx(g["theta"], rel=2e-3)


def test_explicit_scheme_blows_up_past_stability_limit():
    stable = black_scholes_pde(*ARGS, "call", n_space=50, n_time=400, scheme="explicit", grid="uniform")
    unstable = black_scholes_pde(*ARGS, "call", n_space=50, n_time=20, scheme="explicit", grid="uniform")
    assert abs(stable.price - bsm_price(*ARGS[:4], ARGS[4], ARGS[5])) < 0.1
    assert not np.all(np.isfinite(unstable.values)) or np.max(np.abs(unstable.values)) > 1e6
    assert np.max(np.abs(stable.values)) < 500.0


def test_rannacher_removes_gamma_oscillations():
    def wiggle(steps):
        res = black_scholes_pde(100.0, 100.0, 0.25, 0.0, 0.2, 0.0, "call", n_space=800, n_time=10, rannacher_steps=steps)
        S, V = res.grid, res.values
        near = (S > 90) & (S < 110)
        g = np.gradient(np.gradient(V, S), S)[near]
        exact = bsm_greeks(S[near], 100.0, 0.25, 0.0, 0.2)["gamma"]
        return np.max(np.abs(g - exact))
    assert wiggle(0) > 10 * wiggle(4)


def test_american_put_matches_tree_and_psor():
    pen = black_scholes_pde(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", american=True, n_space=400, n_time=400)
    tree = binomial(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", american=True, N=4001, scheme="lr")
    assert pen.price == pytest.approx(tree, abs=1e-3)
    assert pen.price > bsm_price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put") + 0.5
    psor = black_scholes_pde(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", american=True, n_space=120, n_time=60, american_method="psor")
    pen2 = black_scholes_pde(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", american=True, n_space=120, n_time=60)
    assert psor.price == pytest.approx(pen2.price, abs=1e-6)
    assert np.all(pen.values >= np.maximum(100.0 - pen.grid, 0.0) - 1e-9)


def test_american_call_without_dividends_is_european():
    am = black_scholes_pde(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call", american=True)
    eu = black_scholes_pde(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call")
    assert am.price == pytest.approx(eu.price, abs=1e-6)


@pytest.mark.parametrize("btype,H,kind", [("down-and-out", 90.0, "call"), ("up-and-out", 120.0, "put"), ("up-and-out", 130.0, "call")])
def test_barrier_on_grid_matches_closed_form(btype, H, kind):
    res = black_scholes_pde(100.0, 100.0, 0.5, 0.03, 0.25, 0.01, kind, n_space=400, n_time=400, barrier=H, barrier_type=btype)
    exact = barrier_price(100.0, 100.0, H, 0.5, 0.03, 0.25, 0.01, kind, btype)
    assert res.price == pytest.approx(exact, abs=3e-3)


def test_discrete_dividend_matches_monte_carlo_jump_model():
    rng = np.random.default_rng(0)
    n = 400000
    S0, K, T, r, vol, td, D = 100.0, 100.0, 1.0, 0.05, 0.2, 0.5, 3.0
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    s_td = S0 * np.exp((r - 0.5 * vol ** 2) * td + vol * math.sqrt(td) * z1) - D
    s_T = np.maximum(s_td, 0.0) * np.exp((r - 0.5 * vol ** 2) * (T - td) + vol * math.sqrt(T - td) * z2)
    pay = math.exp(-r * T) * np.maximum(s_T - K, 0.0)
    mc, se = pay.mean(), pay.std() / math.sqrt(n)
    res = black_scholes_pde(S0, K, T, r, vol, 0.0, "call", n_space=400, n_time=400, dividends=[(td, D)])
    assert res.price == pytest.approx(mc, abs=4 * se + 5e-3)
    assert res.price < bsm_price(S0, K, T, r, vol)


def test_american_call_exercised_before_large_dividend():
    eu = black_scholes_pde(100.0, 90.0, 1.0, 0.05, 0.2, 0.0, "call", dividends=[(0.5, 8.0)])
    am = black_scholes_pde(100.0, 90.0, 1.0, 0.05, 0.2, 0.0, "call", american=True, dividends=[(0.5, 8.0)])
    assert am.price > eu.price + 0.3


def test_dupire_forward_pde_prices_all_strikes():
    S0, T, r, q = 100.0, 1.0, 0.03, 0.01
    K, C = dupire_forward_pde(S0, T, r, q, lambda k, t: np.full_like(k, 0.2), n_space=400, n_time=200)
    sel = (K > 70) & (K < 140)
    assert np.max(np.abs(C[sel] - bsm_price(S0, K[sel], T, r, 0.2, q))) < 2e-3


def test_forward_and_backward_agree_under_local_vol():
    lv = lambda s, t: 0.15 + 0.1 * np.exp(-((np.asarray(s) - 90.0) / 20.0) ** 2) + 0.05 * t
    K, C = dupire_forward_pde(100.0, 0.5, 0.02, 0.0, lv, n_space=500, n_time=250)
    for strike in (85.0, 100.0, 115.0):
        back = black_scholes_pde(100.0, strike, 0.5, 0.02, 0.0, 0.0, "call", n_space=500, n_time=250, vol_fn=lv).price
        assert np.interp(strike, K, C) == pytest.approx(back, abs=5e-3)


def test_digital_and_no_touch_on_the_grid():
    from edlab.formulas.exotics import cash_or_nothing, no_touch
    d = black_scholes_pde(100.0, 105.0, 0.5, 0.03, 0.25, 0.01, "digital-call", n_space=800, n_time=400).price
    assert d == pytest.approx(cash_or_nothing(100.0, 105.0, 0.5, 0.03, 0.25, 0.01), abs=2e-3)
    nt = black_scholes_pde(100.0, 85.0, 0.5, 0.03, 0.25, 0.01, "digital-call", barrier=85.0, barrier_type="down-and-out", n_space=800, n_time=400).price
    assert nt == pytest.approx(no_touch(100.0, 85.0, 0.5, 0.03, 0.25, 0.01), abs=1e-3)
