import math

import numpy as np
import pytest

from edlab.formulas.black import black_price, bsm_greeks, bsm_price
from edlab.strategies.backtest import deflated_sharpe, expected_max_sharpe, performance, probabilistic_sharpe
from edlab.strategies.structures import (butterfly, calendar, diagonal, iron_condor, ratio_spread, risk_reversal, seagull,
                                         straddle, strangle)
from edlab.strategies.variance import (fair_variance_from_smile, realized_variance, variance_swap_pnl, vix_style_variance,
                                       vol_swap_convexity)

FLAT = lambda K, T: 0.2
S = np.linspace(50, 150, 101)


def test_payoffs():
    assert np.allclose(straddle(100, 1).payoff(S), np.abs(S - 100))
    b = butterfly(90, 100, 110, 1).payoff(S)
    assert b.min() >= 0 and b.max() == pytest.approx(10.0) and b[S == 100][0] == pytest.approx(10.0)
    ic = iron_condor(80, 90, 110, 120, 1).payoff(S)
    assert ic.min() == pytest.approx(-10.0) and ic.max() == 0.0
    assert np.allclose(strangle(90, 110, 1).payoff(S), np.maximum(90 - S, 0) + np.maximum(S - 110, 0))
    assert np.allclose(risk_reversal(90, 110, 1).payoff(S), np.maximum(S - 110, 0) - np.maximum(90 - S, 0))
    assert ratio_spread(100, 90, 1).payoff(np.array([60.0]))[0] == pytest.approx(40 - 60)
    sg = seagull(80, 95, 110, 1).payoff(S)
    assert sg[S == 85][0] == pytest.approx(10.0) and sg[S == 70][0] == pytest.approx(25 - 10)


def test_structure_values_and_greeks():
    rr = risk_reversal(90, 110, 0.5)
    g = rr.greeks(100.0, 0.03, 0.0, FLAT)
    gc = bsm_greeks(100.0, 110, 0.5, 0.03, 0.2)
    gp = bsm_greeks(100.0, 90, 0.5, 0.03, 0.2, 0.0, "put")
    assert g["delta"] == pytest.approx(gc["delta"] - gp["delta"])
    assert straddle(100, 0.5).greeks(100.0, 0.03, 0.0, FLAT)["vega"] > 0
    assert straddle(100, 0.5).greeks(100.0, 0.03, 0.0, FLAT)["theta"] < 0
    cal = calendar(100, 0.25, 1.0)
    assert cal.value(100.0, 0.03, 0.0, FLAT) > 0
    cg = cal.greeks(100.0, 0.03, 0.0, FLAT)
    assert cg["vega"] > 0 and cg["gamma"] < 0 and cg["theta"] > 0
    assert diagonal(100, 0.25, 105, 1.0).value(100.0, 0.03, 0.0, FLAT) == pytest.approx(
        float(bsm_price(100, 105, 1.0, 0.03, 0.2) - bsm_price(100, 100, 0.25, 0.03, 0.2)))
    assert butterfly(90, 100, 110, 0.5).value(100.0, 0.03, 0.0, FLAT) > 0
    skewed = lambda K, T: 0.2 + 0.5 * (100.0 - K) / 100.0
    assert risk_reversal(90, 110, 0.5).value(100.0, 0.03, 0.0, skewed) < risk_reversal(90, 110, 0.5).value(100.0, 0.03, 0.0, FLAT)


def test_variance_replication_flat_and_skewed():
    F, T = 100.0, 0.5
    assert fair_variance_from_smile(lambda k: 0.2, F, T) == pytest.approx(0.04, rel=1e-4)
    smile = lambda k: 0.2 - 0.2 * min(max(k, -0.5), 0.5)
    kv = fair_variance_from_smile(smile, F, T, k_min=math.log(0.4), k_max=math.log(2.5))
    assert kv > 0.04
    K = np.arange(40.0, 250.0, 1.0)
    df = math.exp(-0.04 * T)
    C = [float(black_price(F, k, T, smile(math.log(k / F)), df, "call")) for k in K]
    P = [float(black_price(F, k, T, smile(math.log(k / F)), df, "put")) for k in K]
    assert vix_style_variance(K, C, P, F, T, 0.04) == pytest.approx(kv, rel=0.01)
    Cf = [float(black_price(F, k, T, 0.2, df, "call")) for k in K]
    Pf = [float(black_price(F, k, T, 0.2, df, "put")) for k in K]
    assert vix_style_variance(K, Cf, Pf, F, T, 0.04) == pytest.approx(0.04, rel=0.005)


def test_realized_variance_and_swaps():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.2 / math.sqrt(252), 252 * 40)
    assert realized_variance(100 * np.exp(np.cumsum(r))) == pytest.approx(0.04, rel=0.03)
    assert vol_swap_convexity(0.04, 0.0) == pytest.approx(0.2)
    v = rng.lognormal(math.log(0.04) - 0.5 * 0.5 ** 2, 0.5, 1_000_000)
    assert vol_swap_convexity(v.mean(), v.var()) == pytest.approx(np.sqrt(v).mean(), rel=0.01)
    assert vol_swap_convexity(v.mean(), v.var()) < math.sqrt(v.mean())
    assert variance_swap_pnl(0.04, 0.0625, 1000.0) == pytest.approx(1000 / 0.4 * 0.0225)
    assert variance_swap_pnl(0.04, 0.0225, 1000.0) < 0


def test_performance_and_sharpe_deflation():
    r = np.array([0.1, -0.05, 0.02, 0.03])
    p = performance(r, periods_per_year=1)
    assert p["max_drawdown"] == pytest.approx(0.05)
    assert p["hit_rate"] == 0.75
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 0.05, 240)
    assert 0.1 < probabilistic_sharpe(noise - noise.mean()) < 0.9
    good = rng.normal(0.01, 0.03, 240)
    assert probabilistic_sharpe(good) > 0.99
    assert expected_max_sharpe(100, 0.01) > expected_max_sharpe(10, 0.01) > 0
    assert deflated_sharpe(good, 100, 0.01) < probabilistic_sharpe(good)


def test_sharpe_deflation_details():
    assert expected_max_sharpe(10, 1.0) == pytest.approx(1.5750, abs=2e-3)
    from edlab.intuition.games import expected_max_normal
    assert expected_max_sharpe(10, 1.0) == pytest.approx(expected_max_normal(10), abs=0.05)
    rng = np.random.default_rng(3)
    sym = rng.normal(0.0, 1.0, 400)
    neg = -rng.exponential(1.0, 400)
    sym = (sym - sym.mean()) / sym.std() * 0.04 + 0.01
    neg = (neg - neg.mean()) / neg.std() * 0.04 + 0.01
    assert probabilistic_sharpe(neg) < probabilistic_sharpe(sym)
