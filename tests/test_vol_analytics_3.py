import math

import numpy as np
import pytest

from edlab.analytics.correlation import average_pairwise_correlation, correlation_swap_pnl, implied_correlation, rolling_correlation_measures
from edlab.analytics.events import event_moves, ex_event_vol, fit_event_term_structure, implied_event_move, straddle_pnl_vs_move
from edlab.analytics.intraday import implied_vs_realized_daily, minute_profile, variance_clock_fraction, zero_dte_straddle_path
from edlab.analytics.microstructure import (noise_variance, parzen, realized_kernel, signature_plot, subsampled_rv, two_scale_rv)
from edlab.analytics.termstructure import state_pca


def noisy_path(n=20000, iv=1e-4, omega=2e-4, seed=0):
    rng = np.random.default_rng(seed)
    x = np.concatenate([[0.0], np.cumsum(rng.standard_normal(n) * math.sqrt(iv / n))])
    return x + omega * rng.standard_normal(n + 1)


def test_noise_robust_estimators():
    assert parzen(0.0) == 1.0 and parzen(1.0) == 0.0 and parzen(0.5) == pytest.approx(0.25)
    assert parzen(0.25) == pytest.approx(1 - 6 / 16 + 6 / 64)
    assert parzen(0.75) == pytest.approx(2 * 0.25 ** 3)
    tiny = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    rv_avg = 0.5 * ((3 - 0) ** 2 + (10 - 3) ** 2 + (6 - 1) ** 2)
    nbar = (4 - 2 + 1) / 2
    assert two_scale_rv(tiny, 2) == pytest.approx((rv_avg - nbar / 4 * 30.0) / (1 - nbar / 4))
    iv, omega, n = 1e-4, 2e-4, 20000
    errs_rk, errs_ts = [], []
    for seed in range(5):
        p = noisy_path(n, iv, omega, seed)
        r = np.diff(p)
        rv = float(np.sum(r ** 2))
        assert rv == pytest.approx(iv + 2 * n * omega ** 2, rel=0.05)
        assert noise_variance(r) == pytest.approx(omega ** 2, rel=0.05)
        rk, H = realized_kernel(r)
        assert H > 10
        errs_rk.append(rk / iv - 1)
        errs_ts.append(two_scale_rv(p, 300) / iv - 1)
    assert abs(np.mean(errs_rk)) < 0.12 and abs(np.mean(errs_ts)) < 0.12
    p = noisy_path(n, iv, 0.0, 9)
    assert subsampled_rv(p, 1) == pytest.approx(float(np.sum(np.diff(p) ** 2)))
    sig = signature_plot(noisy_path(n, iv, omega, 3), [1, 5, 25, 100])
    assert np.all(np.diff(sig) < 0)
    rk_clean, _ = realized_kernel(np.diff(p), H=0)
    assert rk_clean == pytest.approx(float(np.sum(np.diff(p) ** 2)))


def test_event_vol():
    T = np.array([0.05, 0.08, 0.12, 0.2, 0.3])
    base, sd, te = 0.25, 0.04, 0.1
    v = np.sqrt((base ** 2 * T + sd ** 2 * (T > te)) / T)
    m = implied_event_move(T[1], v[1], T[2], v[2])
    assert m["event_sd"] == pytest.approx(sd, rel=1e-10)
    assert m["expected_abs_move"] == pytest.approx(sd * math.sqrt(2 / math.pi))
    f = fit_event_term_structure(T, v, te)
    assert f["base_vol"] == pytest.approx(base, rel=1e-8) and f["event_sd"] == pytest.approx(sd, rel=1e-8)
    assert np.allclose(ex_event_vol(T, v, te, sd), base)
    low = implied_event_move(0.1, 0.3, 0.2, 0.2)
    assert low["event_sd"] == 0.0 and low["event_variance"] < 0
    dates = np.array(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"])
    closes = np.array([100.0, 100.0, 110.0, 99.0])
    assert np.allclose(event_moves(dates, closes, ["2026-01-05"], "after"), [math.log(1.1)])
    assert np.allclose(event_moves(dates, closes, ["2026-01-06"], "before"), [math.log(1.1)])
    assert len(event_moves(dates, closes, ["2026-01-03", "2026-01-07"], "after")) == 0
    s = straddle_pnl_vs_move(0.05, [0.02, -0.08, 0.05, 0.01])
    assert s["share_exceeding_implied"] == pytest.approx(0.25) and s["mean_pnl_long_straddle_in_moves"] == pytest.approx(0.04 - 0.05)


def test_correlation():
    w = np.array([0.5, 0.3, 0.2])
    vols = np.array([0.3, 0.25, 0.4])
    rho = 0.45
    C = np.full((3, 3), rho)
    np.fill_diagonal(C, 1.0)
    idx = math.sqrt((w * vols) @ C @ (w * vols))
    assert implied_correlation(idx, w, vols) == pytest.approx(rho)
    assert implied_correlation(float(w @ vols), w, vols) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(C)
    R = (rng.standard_normal((20000, 3)) @ L.T) * vols / math.sqrt(252)
    assert average_pairwise_correlation(R) == pytest.approx(rho, abs=0.02)
    assert average_pairwise_correlation(R, w) == pytest.approx(rho, abs=0.02)
    I = R @ w
    out = rolling_correlation_measures(I, R, w, 2000)
    assert len(out["pairwise"]) == 20000 - 2000 + 1
    assert np.allclose(out["basket_implied_formula"], out["index_formula"])
    assert np.mean(out["basket_implied_formula"]) == pytest.approx(rho, abs=0.03)
    C2 = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.1], [0.1, 0.1, 1.0]])
    R2 = (rng.standard_normal((3000, 3)) @ np.linalg.cholesky(C2).T) * vols / math.sqrt(252)
    o2 = rolling_correlation_measures(R2 @ w, R2, w, 3000)
    v2 = R2.std(axis=0, ddof=1) * math.sqrt(252)
    assert o2["pairwise"][0] == pytest.approx(average_pairwise_correlation(R2, w * v2))
    assert abs(o2["pairwise"][0] - average_pairwise_correlation(R2)) > 0.03
    same = np.column_stack([R[:, 0]] * 3)
    assert rolling_correlation_measures(same[:, 0], same, w, 500)["dispersion"].max() < 1e-6
    assert np.allclose(correlation_swap_pnl([0.5, 0.4], [0.3, 0.6], 100), [-20.0, 20.0])


def test_intraday_and_zero_dte():
    stamps, closes = [], []
    rng = np.random.default_rng(1)
    for day in ("2026-12-14", "2026-12-15"):
        p = 100.0
        for k in range(390):
            h, m = divmod(14 * 60 + 30 + k, 60)
            stamps.append(f"{day}T{h:02d}:{m:02d}:00Z")
            vol = 3e-4 if k < 30 or k >= 360 else 1e-4
            p *= math.exp(vol * rng.standard_normal())
            closes.append(p)
    bins, var = minute_profile(stamps, closes)
    assert bins[0] == 9 * 60 + 31 and bins[-1] == 15 * 60 + 59
    assert var[:29].mean() > 4 * var[100:300].mean()
    f = variance_clock_fraction(var)
    assert f[0] == 0 and f[-1] == pytest.approx(1.0) and np.all(np.diff(f) >= 0)
    flat = zero_dte_straddle_path(7000.0, 0.16)
    assert flat[0] == pytest.approx(7000 * 0.16 / math.sqrt(252) * math.sqrt(2 / math.pi)) and flat[-1] == 0.0
    clock = zero_dte_straddle_path(7000.0, 0.16, var)
    assert clock[30] < flat[30]
    rep = implied_vs_realized_daily([16.0, 16.0], [0.01, -0.01])
    assert rep["mean_realized_abs_move"] == pytest.approx(0.01)
    assert rep["ratio_implied_to_realized"] == pytest.approx(0.16 / math.sqrt(252) * math.sqrt(2 / math.pi) / 0.01)


def test_state_pca():
    rng = np.random.default_rng(0)
    f = rng.standard_normal(500)
    X = np.column_stack([f * 2 + 10, f * 3 + 5, f + 1]) + 1e-6 * rng.standard_normal((500, 3))
    out = state_pca(X)
    assert out["explained"][0] == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(np.abs(out["loadings"][:, 0]), 1 / math.sqrt(3), atol=1e-4)
    assert out["scores"].shape == (500, 3)
    raw = state_pca(X, standardize=False)
    assert np.argmax(np.abs(raw["loadings"][:, 0])) == 1
