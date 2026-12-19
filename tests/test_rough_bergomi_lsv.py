import math

import numpy as np
import pytest

from edlab.models.localvol import SliceSurface, simulate_local_vol_curve
from edlab.models.lsv import conditional_mean, forward_start_vols, simulate_lsv
from edlab.models.rough import (_hybrid_kernel, bergomi_vol_of_vol, forward_variance_from_term, simulate_bergomi2f, simulate_rbergomi,
                                volterra_hybrid)
from edlab.vol.rational import implied_vol_rational
from edlab.vol.svi import SVI


def iv(S, F, K, T):
    out = []
    for k in K:
        if k < F:
            out.append(implied_vol_rational(np.mean(np.maximum(k - S, 0.0)), F, k, T, kind="put"))
        else:
            out.append(implied_vol_rational(np.mean(np.maximum(S - k, 0.0)), F, k, T))
    return np.array(out)


def test_forward_variance_curve():
    xi = forward_variance_from_term([0.25, 1.0], [0.01, 0.0475])
    assert np.allclose(xi(np.array([0.1, 0.25, 0.5, 2.0])), [0.04, 0.05, 0.05, 0.05])


def test_volterra_variance_and_kernel():
    H, n, dt = 0.1, 100, 0.01
    G = _hybrid_kernel(H - 0.5, n, dt)
    assert G[0] == 0 and G[1] == 0 and np.all(np.diff(G[2:]) < 0)
    Y, _ = volterra_hybrid(40_000, n, dt, H, np.random.default_rng(0))
    t = np.arange(n + 1) * dt
    assert np.allclose(np.var(Y[:, [10, 50, 100]], axis=0), t[[10, 50, 100]] ** (2 * H), rtol=0.05)
    Y2, W = volterra_hybrid(40_000, n, dt, 0.3, np.random.default_rng(1))
    assert np.var(Y2[:, -1]) == pytest.approx(1.0, rel=0.04)
    assert np.var(W.sum(axis=1)) == pytest.approx(1.0, rel=0.03)


def test_rbergomi_martingale_variance_and_skew():
    xi = forward_variance_from_term([1.0], [0.04])
    t, S, V = simulate_rbergomi(100.0, xi, 0.1, 1.9, -0.9, 1.0, 252, 40_000, seed=1)
    assert np.mean(S[:, -1]) == pytest.approx(100.0, rel=3e-3)
    assert np.mean(V[:, 126]) == pytest.approx(0.04, rel=0.05)
    K = np.array([95.0, 105.0])
    sk_short = np.diff(iv(S[:, 21], 100.0, K, t[21]))[0] / math.log(105 / 95)
    sk_long = np.diff(iv(S[:, 252], 100.0, K, 1.0))[0] / math.log(105 / 95)
    assert sk_short < sk_long < 0
    ratio = math.log(sk_short / sk_long) / math.log(t[21] / 1.0)
    assert -0.6 < ratio < -0.25
    _, Sf, _ = simulate_rbergomi(100.0, xi, 0.1, 1e-8, 0.0, 1.0, 50, 40_000, seed=2)
    assert iv(Sf[:, -1], 100.0, [100.0], 1.0)[0] == pytest.approx(0.2, abs=3e-3)


def test_bergomi_two_factor():
    xi = forward_variance_from_term([1.0], [0.04])
    t, S = simulate_bergomi2f(100.0, xi, 1.0, 252, 40_000, 2.0, 0.25, 8.0, 0.35, 0.7, -0.7, -0.5, seed=1)
    assert np.mean(S[:, -1]) == pytest.approx(100.0, rel=4e-3)
    v = iv(S[:, -1], 100.0, [90.0, 100.0, 110.0], 1.0)
    assert v[0] > v[1] > v[2]
    assert v[1] == pytest.approx(0.2, abs=0.01)
    lr = np.diff(np.log(S), axis=1)
    assert np.mean(np.sum(lr ** 2, axis=1)) == pytest.approx(0.04, rel=0.01)
    assert bergomi_vol_of_vol(0.0, 2.0, 0.25, 8.0, 0.35, 0.7) == pytest.approx(2.0)
    vv = bergomi_vol_of_vol([0.1, 1.0], 2.0, 0.25, 8.0, 0.35, 0.7)
    assert vv[0] > vv[1]
    _, S0 = simulate_bergomi2f(100.0, xi, 1.0, 100, 40_000, 1e-8, 0.25, 8.0, 0.35, 0.7, 0.0, 0.0, seed=2)
    assert iv(S0[:, -1], 100.0, [100.0], 1.0)[0] == pytest.approx(0.2, abs=3e-3)


def skew_surface():
    s1 = SVI(0.002, 0.04, -0.7, 0.02, 0.08)
    s2 = SVI(0.010, 0.10, -0.7, 0.04, 0.15)
    return SliceSurface(100.0, [0.25, 1.0], [s1, s2], [100.5, 102.0], [0.99, 0.96])


def test_conditional_mean():
    x = np.linspace(-1, 1, 2001)
    y = 2 * x + 1
    assert np.allclose(conditional_mean(x, y, np.array([-0.5, 0.0, 0.5]), 0.02), [0.0, 1.0, 2.0], atol=1e-3)


def test_lsv_reprices_local_vol_vanillas():
    s = skew_surface()
    grid = np.linspace(0, 1.0, 101)
    K = np.array([85.0, 100.0, 115.0])
    target = s.implied_vol(K, 1.0)
    paths, lev = simulate_lsv(s, 2.0, 0.04, 0.6, -0.6, 0.04, grid, 60_000, seed=4, return_leverage=True)
    F = float(s.forward(1.0))
    assert paths[:, -1].mean() / F == pytest.approx(1.0, abs=1e-3)
    ST = paths[:, -1] * F / paths[:, -1].mean()
    assert np.max(np.abs(iv(ST, F, K, 1.0) - target)) < 6e-3
    assert len(lev) == 99 and np.all(np.isfinite(lev[-1][2]))
    lvp = simulate_local_vol_curve(s, grid, 60_000, seed=5)
    fs_lv = forward_start_vols(lvp, grid, 0.5, 1.0, [0.9, 1.0, 1.1])
    fs_lsv = forward_start_vols(paths, grid, 0.5, 1.0, [0.9, 1.0, 1.1])
    assert (fs_lsv[0] - fs_lsv[2]) > (fs_lv[0] - fs_lv[2])


def test_forward_start_vols_in_black_with_drift():
    from edlab.exotics.models import simulate_black
    grid = np.linspace(0, 1.0, 53)
    paths = simulate_black(100.0, 0.08, 0.0, 0.2, grid, 100_000, seed=7)
    v = forward_start_vols(paths, grid, 0.5, 1.0, [0.9, 1.0, 1.1])
    assert np.allclose(v, 0.2, atol=3e-3)


def test_heston_term_structure_fit_and_stability():
    from edlab.models.heston_term import fit_heston_term, heston_expected_variance, stability_report
    T = np.array([9, 30, 91, 182]) / 365
    assert heston_expected_variance(1e-12, 2.0, 0.04, 0.09) == pytest.approx(0.09)
    assert heston_expected_variance(1e6, 2.0, 0.04, 0.09) == pytest.approx(0.04, rel=1e-5)
    assert heston_expected_variance(1.0, 2.0, 0.04, 0.09) == pytest.approx(0.04 + 0.05 * (1 - math.exp(-2)) / 2)
    v = heston_expected_variance(T, 3.0, 0.05, 0.02)
    p = fit_heston_term(T, v)
    assert p["kappa"] == pytest.approx(3.0, rel=1e-3) and p["theta"] == pytest.approx(0.05, rel=1e-4) and p["v0"] == pytest.approx(0.02, rel=1e-4)
    x = np.array([1.0, 1.1, 1.0, 1.1, 30.0])
    r = stability_report(x, lower=1.0, upper=30.0)
    assert r["share_at_lower_bound"] == pytest.approx(0.4) and r["share_at_upper_bound"] == pytest.approx(0.2)
    assert r["median"] == pytest.approx(1.1)
    rng = np.random.default_rng(0)
    ar = np.zeros(20000)
    for i in range(1, len(ar)):
        ar[i] = 0.9 * ar[i - 1] + rng.standard_normal()
    rep = stability_report(ar + 100)
    assert rep["lag1_autocorrelation"] == pytest.approx(0.9, abs=0.01)
    assert rep["half_life_days"] == pytest.approx(math.log(0.5) / math.log(0.9), rel=0.05)
