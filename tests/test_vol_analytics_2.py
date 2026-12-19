import math

import numpy as np
import pytest

from edlab.analytics.garch_ext import EGARCH, GJR, fit_egarch, fit_gjr, simulate_egarch, simulate_gjr
from edlab.analytics.jumps import bipower_variation, bns_jump_test, intraday_profile, realized_variance, variance_split_overnight
from edlab.analytics.realized import Garch11
from edlab.analytics.termstructure import episodes, pca, slope_ratio
from edlab.formulas.black import black_price
from edlab.vol.moments import bkm_moments, cboe_skew_index, delta_skew_metrics, strike_for_forward_delta


def test_gjr_reduces_to_garch_and_has_leverage():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 500)
    g = GJR(1e-6, 0.05, 0.0, 0.9)
    assert np.allclose(g.variances(r)[1:-1], Garch11(1e-6, 0.05, 0.9).filter(r)[1:], rtol=1e-12) or np.allclose(g.variances(r)[1:], [1e-6 + 0.05 * x * x + 0.9 * h for x, h in zip(r, g.variances(r)[:-1])])
    lev = GJR(1e-6, 0.02, 0.1, 0.9)
    ni = lev.news_impact([-0.02, 0.02])
    assert ni[0] > ni[1]
    assert lev.persistence == pytest.approx(0.97)
    f = lev.forecast(2 * lev.long_run_variance, 500)
    assert f[0] == pytest.approx(2 * lev.long_run_variance) and f[-1] == pytest.approx(lev.long_run_variance, rel=1e-3)


def test_gjr_fit_recovers_parameters():
    true = GJR(2e-6, 0.02, 0.12, 0.90)
    r = simulate_gjr(true, 8000, seed=1)
    fit, ll = fit_gjr(r)
    assert fit.gamma == pytest.approx(0.12, abs=0.04)
    assert fit.persistence == pytest.approx(true.persistence, abs=0.02)
    assert np.isfinite(ll)


def test_egarch_fit_recovers_asymmetry():
    true = EGARCH(-0.2, 0.12, -0.10, 0.98)
    r = simulate_egarch(true, 8000, seed=2)
    fit, ll = fit_egarch(r)
    assert fit.gamma == pytest.approx(-0.10, abs=0.03)
    assert fit.beta == pytest.approx(0.98, abs=0.01)
    ni = fit.news_impact([-0.02, 0.02], h=float(np.var(r)))
    assert ni[0] > ni[1]


def test_bipower_robust_to_jumps():
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.001, 78 * 50)
    assert bipower_variation(r) == pytest.approx(realized_variance(r), rel=0.05)
    assert bns_jump_test(r)["p_value"] > 0.01
    day = r[:78].copy()
    rj = day.copy()
    rj[40] += 0.01
    t = bns_jump_test(rj)
    assert t["p_value"] < 1e-3 and t["jump_share"] > 0.3
    assert bipower_variation(rj) < 0.6 * realized_variance(rj)
    assert bipower_variation(rj) < 2 * bipower_variation(day)


def test_intraday_profile_and_overnight_split():
    t = np.tile(np.arange(5), 200)
    rng = np.random.default_rng(4)
    scale = np.array([3.0, 1.0, 1.0, 1.0, 2.0])
    r = rng.normal(0, 1, len(t)) * scale[t]
    keys, prof = intraday_profile(t, r)
    assert prof.sum() == pytest.approx(1.0)
    assert prof[0] > prof[1] and prof[4] > prof[2]
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    o = c * np.exp(rng.normal(0, 0.01, 300))
    s = variance_split_overnight(o, o, o, c)
    assert s["overnight_share"] == pytest.approx(2 / 3, abs=0.08)


def test_pca_recovers_level_factor_and_episodes():
    rng = np.random.default_rng(5)
    level = rng.normal(0, 1, 2000)
    slope = rng.normal(0, 0.3, 2000)
    X = np.column_stack([level + slope * w + 0.05 * rng.normal(0, 1, 2000) for w in (-1, -0.3, 0.3, 1)])
    out = pca(X)
    assert out["explained"][0] > 0.85
    assert np.all(out["loadings"][:, 0] > 0)
    assert np.sign(out["loadings"][0, 1]) != np.sign(out["loadings"][-1, 1])
    s, l = episodes([0, 1, 1, 0, 0, 1, 1, 1, 0, 1])
    assert list(s) == [1, 5, 9] and list(l) == [2, 3, 1]
    assert np.allclose(slope_ratio([20.0], [25.0]), [0.8])


def test_bkm_moments():
    F, T, df = 100.0, 0.25, math.exp(-0.01)
    K = np.linspace(20, 300, 5000)
    flat = bkm_moments(K, black_price(F, K, T, 0.2, df, "call"), black_price(F, K, T, 0.2, df, "put"), F, T, df)
    assert flat["vol"] == pytest.approx(0.2, rel=1e-3)
    assert abs(flat["skewness"]) < 1e-3 and flat["kurtosis"] == pytest.approx(3.0, abs=0.01)
    v = np.maximum(0.2 - 0.3 * np.log(K / F), 0.05)
    sk = bkm_moments(K, black_price(F, K, T, v, df, "call"), black_price(F, K, T, v, df, "put"), F, T, df)
    assert sk["skewness"] < -0.5 and sk["kurtosis"] > 3.5
    assert cboe_skew_index(sk["skewness"]) > 100


def test_delta_skew_metrics():
    flat = delta_skew_metrics(lambda k: 0.2, 100.0, 0.5)
    assert abs(flat["rr25"]) < 1e-12 and abs(flat["bf25"]) < 1e-12
    from scipy.stats import norm
    K = strike_for_forward_delta(lambda k: 0.2, 100.0, 0.5, 0.25)
    d1 = (math.log(100.0 / K) + 0.5 * 0.04 * 0.5) / (0.2 * math.sqrt(0.5))
    assert norm.cdf(d1) == pytest.approx(0.25, abs=1e-8)
    m = delta_skew_metrics(lambda k: max(0.2 - 0.3 * k + 0.2 * k * k, 0.05), 100.0, 0.25)
    assert m["rr25"] < 0 and m["bf25"] > 0 and m["rr10"] < m["rr25"]


def test_egarch_forecast_mean_reverts():
    m = EGARCH(-0.2, 0.12, -0.1, 0.98)
    f = m.forecast(4e-4, 2000)
    assert f[0] == pytest.approx(4e-4)
    assert f[-1] == pytest.approx(math.exp(-0.2 / 0.02), rel=1e-6)
