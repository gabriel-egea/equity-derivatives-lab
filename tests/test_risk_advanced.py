import math

import numpy as np
import pytest

from edlab.formulas.black import black_price, bsm_greeks
from edlab.models.localvol import SliceSurface
from edlab.risk.backtest import basel_traffic_light, christoffersen, conditional_coverage, kupiec_pof, pla_test, rolling_hs_var
from edlab.risk.margin import portfolio_margin, reg_t_short_index_option, scenario_margin, span_like
from edlab.risk.surface_risk import SurfaceBook, limit_utilization, pca_vol_scenarios
from edlab.vol.svi import SVI


def surf(flat=False):
    if flat:
        s1, s2 = SVI(0.04 * 0.25, 0.0, 0.0, 0.0, 0.1), SVI(0.04, 0.0, 0.0, 0.0, 0.1)
    else:
        s1, s2 = SVI(0.002, 0.04, -0.7, 0.02, 0.08), SVI(0.010, 0.10, -0.7, 0.04, 0.15)
    return SliceSurface(100.0, [0.25, 1.0], [s1, s2], [100.5, 102.0], [0.99, 0.96])


def test_flat_surface_matches_black_scholes_greeks():
    b = SurfaceBook(surf(True)).add(95, 1.0, "put", 2).add(105, 0.25, "call", -1)
    F1, F2 = 102.0, 100.5
    v = 2 * float(black_price(F1, 95, 1.0, 0.2, 0.96, "put")) - float(black_price(F2, 105, 0.25, 0.2, 0.99, "call"))
    assert b.value() == pytest.approx(v)
    for R in (0.0, 1.0, 2.0):
        g = b.shadow_greeks(R)
        r1, q1 = -math.log(0.96), -math.log(0.96) - math.log(1.02)
        r2, q2 = -math.log(0.99) / 0.25, -math.log(0.99) / 0.25 - math.log(1.005) / 0.25
        d = 2 * bsm_greeks(100, 95, 1.0, r1, 0.2, q1, "put")["delta"] - bsm_greeks(100, 105, 0.25, r2, 0.2, q2, "call")["delta"]
        assert g["delta"] == pytest.approx(d, rel=1e-5)
    vb = b.vega_by_expiry(bump=1e-5)
    assert vb[1.0] == pytest.approx(2 * bsm_greeks(100, 95, 1.0, r1, 0.2, q1, "put")["vega"] / 100, rel=1e-3)
    nv, _ = b.normalized_vega(ref_T=0.25, bump=1e-5)
    assert nv == pytest.approx(vb[0.25] + vb[1.0] * 0.5, rel=1e-9)


def test_shadow_delta_follows_skew_stickiness():
    b = SurfaceBook(surf()).add(90, 0.25, "put", 1)
    g0, g1, g2 = b.shadow_greeks(0.0), b.shadow_greeks(1.0), b.shadow_greeks(2.0)
    assert g0["delta"] > g1["delta"] > g2["delta"]
    assert g1["delta"] - g0["delta"] == pytest.approx(g2["delta"] - g1["delta"], rel=0.05)
    o = b.options[0]
    F = float(b.surface.forward(0.25))
    k = math.log(90 / F)
    h = 1e-4
    skew = (math.sqrt(b.surface.total_variance(np.array([k + h]), 0.25)[0] / 0.25) - math.sqrt(b.surface.total_variance(np.array([k - h]), 0.25)[0] / 0.25)) / (2 * h)
    vega = (b.value(vol_shift=lambda o: 1e-5) - b.value()) / 1e-5
    assert g1["delta"] - g0["delta"] == pytest.approx(vega * skew / 100.0, rel=0.02)


def test_vega_by_delta_partitions_total_vega():
    b = SurfaceBook(surf()).add(80, 1.0, "put", -3).add(95, 0.25, "put", 2).add(100, 1.0, "call", 1).add(115, 0.25, "call", -2)
    vd = b.vega_by_delta(bump=1e-6)
    ve = b.vega_by_expiry(bump=1e-6)
    assert sum(vd.values()) == pytest.approx(sum(ve.values()), rel=1e-4)
    single = SurfaceBook(surf()).add(100, 1.0, "call", 1)
    d = single.call_delta(single.options[0])
    vd1 = single.vega_by_delta(bump=1e-6)
    nodes = [0.10, 0.25, 0.50, 0.75, 0.90]
    j = int(np.searchsorted(nodes, d))
    w_hi = (d - nodes[j - 1]) / (nodes[j] - nodes[j - 1])
    total = sum(vd1.values())
    names = ["10d call", "25d call", "ATM", "25d put", "10d put"]
    assert vd1[names[j]] / total == pytest.approx(w_hi, rel=1e-4)
    sc = b.scenario(0.0, lambda T: 0.01 if T == 1.0 else 0.0)
    assert sc == pytest.approx(b.vega_by_expiry(bump=0.01)[1.0] * 1.0, rel=1e-9)


def test_pca_scenarios_and_limits():
    L = np.array([[0.5, 0.7, 0.4], [0.5, 0.1, -0.6], [0.5, -0.3, -0.3], [0.5, -0.6, 0.6]])
    sc = pca_vol_scenarios(L, [0.04, 0.01, 0.005], [0.025, 0.08, 0.25, 0.5])
    assert set(sc) == {"level+", "level-", "slope+", "slope-", "curvature+", "curvature-"}
    assert np.allclose(sc["level+"][1], 2 * 0.04 * L[:, 0]) and np.allclose(sc["slope-"][1], -2 * 0.01 * L[:, 1])
    u = limit_utilization({"vega": -150.0, "delta": 20.0}, {"vega": 200.0, "gamma": 5.0})
    assert u == {"vega": 0.75}


def test_var_backtests():
    k = kupiec_pof(2, 250, 0.99)
    assert k["expected"] == pytest.approx(2.5) and k["p_value"] > 0.7
    k10 = kupiec_pof(10, 250, 0.99)
    assert k10["p_value"] < 0.001
    k0 = kupiec_pof(0, 250, 0.99)
    assert k0["lr"] == pytest.approx(-2 * 250 * math.log(0.99))
    hits = np.zeros(500, int)
    hits[[10, 11, 12, 13, 14]] = 1
    c = christoffersen(hits)
    assert c["transitions"] == [493, 1, 1, 4] and c["p_value"] < 0.001
    spread = np.zeros(500, int)
    spread[[10, 110, 210, 310, 410]] = 1
    assert christoffersen(spread)["p_value"] > 0.5
    cc = conditional_coverage(hits, 0.99)
    assert cc["lr"] == pytest.approx(cc["kupiec"]["lr"] + cc["independence"]["lr_independence"])
    assert basel_traffic_light(4) == ("green", 0.0) and basel_traffic_light(7) == ("yellow", 0.65) and basel_traffic_light(10)[0] == "red"
    rng = np.random.default_rng(0)
    p = rng.standard_normal(3000)
    v = rolling_hs_var(p, 1000, 0.99)
    assert np.isnan(v[999]) and v[2000] == pytest.approx(-np.quantile(p[1000:2000], 0.01))
    assert np.nanmean(p[1000:] < -v[1000:]) == pytest.approx(0.01, abs=0.006)


def test_pla():
    rng = np.random.default_rng(1)
    h = rng.standard_normal(250)
    assert pla_test(h, h + 0.01 * rng.standard_normal(250))["zone"] == "green"
    assert pla_test(h, rng.standard_normal(250))["zone"] == "red"
    amber = pla_test(h, h + 0.7 * rng.standard_normal(250))
    assert amber["zone"] == "amber"
    assert pla_test(h, 3 * h)["zone"] == "red"


def test_margin():
    m = reg_t_short_index_option(50.0, 7000.0, 6500.0, "put")
    assert m == pytest.approx(100 * max(50 + 0.15 * 7000 - 500, 50 + 0.10 * 6500))
    deep = reg_t_short_index_option(1.0, 7000.0, 4000.0, "put")
    assert deep == pytest.approx(100 * (1.0 + 0.10 * 4000))
    call = reg_t_short_index_option(80.0, 7000.0, 7000.0, "call")
    assert call == pytest.approx(100 * (80 + 0.15 * 7000))

    def short_put(ds, dv):
        return -float(black_price(7000 * math.exp(ds), 6500.0, 0.25, 0.2 + dv, 1.0, "put"))
    pm, losses = portfolio_margin(short_put)
    assert pm == pytest.approx(short_put(0, 0) - short_put(-0.08, 0))
    assert len(losses) == 11
    sm, sl = span_like(short_put, 0.06, 0.03)
    assert len(sl) == 16 and sm >= short_put(0, 0) - short_put(-0.06, 0.03)
    assert sm >= 0.35 * (short_put(0, 0) - short_put(-0.18, 0.0)) - 1e-9
    flat, _ = scenario_margin(lambda a, b: 1.0, [0.1, -0.1])
    assert flat == 0.0
