import math

import numpy as np
import pytest

from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.hedging.dynamic import (derman_kamal_std, gamma_scalp, hedge_paths, leland_vol, optimize_hedge,
                                   smile_adjusted_delta, whalley_wilmott_halfwidth)
from edlab.methods.montecarlo import gbm_paths, normals


def paths(n_paths=4000, n_steps=100, S=100.0, T=0.25, r=0.0, q=0.0, vol=0.2, seed=1):
    return gbm_paths(S, r, q, vol, T, normals(n_paths, n_steps, rng=np.random.default_rng(seed)))


def test_zero_vol_world_is_riskless():
    p = np.tile(100.0 * np.exp(0.03 * np.linspace(0, 1, 51)), (3, 1))
    res = hedge_paths(p, 90.0, 1.0, 0.03, 1e-4, kind="call")
    assert np.allclose(res.pnl, 0.0, atol=1e-6)


def test_hedging_error_shrinks_like_one_over_sqrt_n():
    stds = []
    for n in (25, 100, 400):
        res = hedge_paths(paths(3000, n), 100.0, 0.25, 0.0, 0.2)
        stds.append(res.std)
        assert abs(res.mean) < 4 * res.std / math.sqrt(3000) + 1e-3
    assert stds[0] / stds[1] == pytest.approx(2.0, rel=0.15)
    assert stds[1] / stds[2] == pytest.approx(2.0, rel=0.15)


def test_derman_kamal_formula_matches_simulation():
    res = hedge_paths(paths(6000, 63), 100.0, 0.25, 0.0, 0.2)
    assert res.std == pytest.approx(derman_kamal_std(100.0, 100.0, 0.25, 0.2, 63), rel=0.08)


def test_hedging_at_realized_vol_locks_in_price_difference():
    p = paths(3000, 400, vol=0.25, r=0.02, q=0.01)
    res = hedge_paths(p, 100.0, 0.25, 0.02, 0.20, hedge_vol=0.25, q=0.01)
    lock = (bsm_price(100.0, 100.0, 0.25, 0.02, 0.20, 0.01) - bsm_price(100.0, 100.0, 0.25, 0.02, 0.25, 0.01)) * math.exp(0.02 * 0.25)
    assert res.mean == pytest.approx(lock, abs=0.03)
    assert res.std < 1.15 * derman_kamal_std(100.0, 100.0, 0.25, 0.25, 400, 0.02, 0.01)
    at_implied = hedge_paths(p, 100.0, 0.25, 0.02, 0.20, q=0.01)
    assert at_implied.mean == pytest.approx(lock, abs=0.1)
    assert at_implied.std > 2 * res.std


def test_short_option_loses_when_realized_exceeds_implied():
    res = hedge_paths(paths(3000, 100, vol=0.3), 100.0, 0.25, 0.0, 0.2)
    assert res.mean < -0.5


def test_put_and_dividends_unbiased():
    p = paths(4000, 200, r=0.04, q=0.03)
    res = hedge_paths(p, 105.0, 0.25, 0.04, 0.2, q=0.03, kind="put")
    assert abs(res.mean) < 0.03


def test_costs_reduce_pnl_and_leland_restores_it():
    p = paths(4000, 63)
    k = 0.002
    plain = hedge_paths(p, 100.0, 0.25, 0.0, 0.2, cost=k / 2)
    assert plain.mean < -3 * plain.std / math.sqrt(4000)
    sl = leland_vol(0.2, k, 0.25 / 63)
    lel = hedge_paths(p, 100.0, 0.25, 0.0, sl, hedge_vol=sl, cost=k / 2)
    entry_exit = k / 2 * (bsm_greeks(100.0, 100.0, 0.25, 0.0, sl)["delta"] * 100.0 + np.mean(p[:, -1] * (p[:, -1] > 100.0)))
    assert abs(lel.mean + entry_exit) < abs(plain.mean) / 8


def test_leland_long_position_lowers_vol():
    assert leland_vol(0.2, 0.002, 1 / 252, position=1.0) < 0.2 < leland_vol(0.2, 0.002, 1 / 252)
    with pytest.raises(ValueError):
        leland_vol(0.2, 0.05, 1 / 252, position=1.0)


def test_band_hedging_trades_less_at_similar_risk():
    p = paths(2000, 252, T=1.0)
    time_based = hedge_paths(p, 100.0, 1.0, 0.0, 0.2, cost=0.001)
    ww = hedge_paths(p, 100.0, 1.0, 0.0, 0.2, cost=0.001, band="whalley-wilmott", risk_aversion=1.0)
    assert ww.costs.mean() < 0.6 * time_based.costs.mean()
    assert ww.std < 2.0 * time_based.std
    width = whalley_wilmott_halfwidth(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, "call", 0.001, 1.0)
    assert 0 < width < 0.5


def test_fixed_band_zero_equals_continuous_rebalancing():
    p = paths(50, 50)
    a = hedge_paths(p, 100.0, 0.25, 0.0, 0.2)
    b = hedge_paths(p, 100.0, 0.25, 0.0, 0.2, band=0.0)
    assert np.allclose(a.pnl, b.pnl)


def test_optimize_hedge_neutralizes_when_feasible():
    target = np.array([30.0, -2.0, -50.0])
    A = np.array([[1.0, 0.5, -0.4], [0.0, 0.03, 0.025], [0.0, 20.0, 25.0]])
    w = optimize_hedge(target, A)
    assert np.allclose(A @ w + target, 0.0, atol=1e-8)
    w_cost = optimize_hedge(target, A, costs=[0.0, 0.5, 0.5])
    assert np.abs(w_cost[1:]).sum() < np.abs(w[1:]).sum()


def test_smile_adjusted_delta_negative_skew_lowers_delta():
    g = bsm_greeks(100.0, 100.0, 0.25, 0.0, 0.2, 0.0, "call")
    adj = smile_adjusted_delta(g["delta"], g["vega"], 100.0, -0.3)
    assert adj < g["delta"]
    assert adj == pytest.approx(g["delta"] - 0.3 * g["vega"] / 100.0)


def test_gamma_scalp_pnl_matches_gamma_theory_and_sign():
    rng = np.random.default_rng(3)
    for real, sign in ((0.35, 1), (0.10, -1)):
        r = rng.normal(-0.5 * real ** 2 / 252, real / math.sqrt(252), 21)
        closes = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
        out = gamma_scalp(closes, 100.0, 21 / 252, 0.2)
        assert np.sign(out["pnl"]) == sign
        assert out["pnl"] == pytest.approx(out["gamma_theory_pnl"], abs=0.25 * abs(out["pnl"]) + 0.1)


def test_vol_mismatch_density_sign():
    from edlab.hedging.dynamic import vol_mismatch_pnl_density
    assert vol_mismatch_pnl_density(100.0, 100.0, 0.25, 0.0, 0.2, 0.3) < 0
    assert vol_mismatch_pnl_density(100.0, 100.0, 0.25, 0.0, 0.2, 0.1) > 0
    assert vol_mismatch_pnl_density(100.0, 100.0, 0.25, 0.0, 0.2, 0.3, position=1.0) > 0
