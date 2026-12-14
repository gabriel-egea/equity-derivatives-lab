import math

import numpy as np
import pytest

from edlab.marketmaking.quoting import (american_call_early_exercise_before_dividend, avellaneda_stoikov, box_rates, glft,
                                        glosten_milgrom, microprice, option_quote, order_imbalance)
from edlab.marketmaking.simulation import (glosten_milgrom_path, informed_flow_expected_pnl, pin_risk,
                                           simulate_avellaneda_stoikov, simulate_informed_flow, simulate_option_market_maker)


def test_avellaneda_stoikov_reservation_moves_against_inventory():
    b0, a0, r0 = avellaneda_stoikov(100.0, 0, 0.1, 2.0, 0.5, 1.5)
    b1, a1, r1 = avellaneda_stoikov(100.0, 3, 0.1, 2.0, 0.5, 1.5)
    assert r0 == 100.0 and r1 < r0
    assert a1 - b1 == pytest.approx(a0 - b0)
    assert a0 - b0 == pytest.approx(0.1 * 4 * 0.5 + 20 * math.log(1 + 0.1 / 1.5))


def test_avellaneda_stoikov_paper_numbers():
    inv = simulate_avellaneda_stoikov("inventory", n_paths=1000, seed=1).stats()
    sym = simulate_avellaneda_stoikov("symmetric", n_paths=1000, seed=1).stats()
    assert inv["std_pnl"] < 0.65 * sym["std_pnl"]
    assert inv["std_final_inventory"] < 0.5 * sym["std_final_inventory"]
    assert inv["mean_pnl"] == pytest.approx(65, rel=0.12)
    assert sym["mean_pnl"] == pytest.approx(68, rel=0.12)


def test_glft_symmetric_at_zero_and_skewed_with_inventory():
    b, a = glft(100.0, 0, 0.1, 2.0, 140.0, 1.5)
    assert 100.0 - b == pytest.approx(a - 100.0)
    b2, a2 = glft(100.0, 2, 0.1, 2.0, 140.0, 1.5)
    assert b2 < b and a2 < a


def test_glosten_milgrom_spread_and_bayes():
    bid, ask, pb, ps = glosten_milgrom(90.0, 110.0, 0.5, 0.0)
    assert bid == ask == 100.0
    bid, ask, pb, ps = glosten_milgrom(90.0, 110.0, 0.5, 0.3)
    assert ask - 100.0 == pytest.approx(100.0 - bid)
    assert ask == pytest.approx(90 + 20 * 0.65)
    assert bid < 100.0 < ask
    path = glosten_milgrom_path(90.0, 110.0, True, 0.3, 200, seed=2)
    assert path[-1, 2] > 0.99
    assert path[-1, 1] - path[-1, 0] < 0.05 * (path[0, 1] - path[0, 0])


def test_microprice_and_imbalance():
    assert microprice(99.0, 101.0, 10, 10) == 100.0
    assert microprice(99.0, 101.0, 90, 10) == pytest.approx(100.8)
    assert order_imbalance(90, 10) == pytest.approx(0.8)


def test_informed_flow_simulation_matches_closed_form():
    for h in (0.2, 0.5, 0.9, 1.2):
        sim = simulate_informed_flow(h, seed=3)
        assert sim["pnl_per_arrival"] == pytest.approx(informed_flow_expected_pnl(h, 1.0, 0.2, 0.5), abs=0.01)
    assert simulate_informed_flow(0.1)["pnl_per_arrival"] < 0


def test_option_quote_skews_against_inventory():
    b, a = option_quote(10.0, 2.0, 0.01)
    assert (b, a) == pytest.approx((9.98, 10.02))
    b2, a2 = option_quote(10.0, 2.0, 0.01, vega_inventory=-100.0, skew_per_vega=1e-4)
    assert b2 > b and a2 > a


def test_box_rates_recover_rate_from_consistent_quotes():
    T, r, F = 0.5, 0.04, 100.0
    K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    df = math.exp(-r * T)
    c = df * np.maximum(F - K, 0) + 3.0
    p = c - df * (F - K)
    out = box_rates(K, c - 0.01, c + 0.01, p - 0.01, p + 0.01, T)
    wide = out["width"] == 40.0
    assert out["lend_rate"][wide][0] < r < out["borrow_rate"][wide][0]
    assert out["borrow_rate"][wide][0] - out["lend_rate"][wide][0] == pytest.approx(2 * 0.04 / (40 * df) / T, rel=0.05)


def test_early_exercise_rule():
    assert american_call_early_exercise_before_dividend(100.0, 2.0, 0.05, 0.1)
    assert not american_call_early_exercise_before_dividend(100.0, 0.2, 0.05, 0.1)


def test_pin_risk_largest_at_the_strike():
    at, _ = pin_risk(100.0, 100.0, 0.005, 0.02, seed=1)
    away, assigned = pin_risk(100.0, 104.0, 0.005, 0.02, seed=1)
    assert at.std() > 5 * away.std()
    assert assigned.mean() > 99


def test_option_market_maker_edge_positive_and_skew_reduces_inventory():
    rng = np.random.default_rng(0)
    n = 160
    spot = 7000.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    vix = np.full(n, 0.18)
    a = simulate_option_market_maker(spot, vix, -1.0, skew_per_vega=0.0, seed=1)
    b = simulate_option_market_maker(spot, vix, -1.0, skew_per_vega=1e-6, seed=1)
    assert all(d["edge"] >= 0 for d in a)
    inv_a = np.abs([d["vega_inventory"] for d in a]).mean()
    inv_b = np.abs([d["vega_inventory"] for d in b]).mean()
    assert inv_b < 0.8 * inv_a
