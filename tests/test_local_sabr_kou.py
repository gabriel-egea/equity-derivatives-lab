import math

import numpy as np
import pytest

from edlab.formulas.black import black_price
from edlab.methods.fourier import cf_kou, cos_price
from edlab.methods.pde import dupire_forward_pde
from edlab.models.localvol import AndreasenHuge, SliceSurface, simulate_local_vol_curve
from edlab.vol.rational import implied_vol_rational
from edlab.vol.sabr import (bartlett_delta, fit_normal_sabr, normal_sabr_vol, obloj, sabr_backbone, simulate_sabr)
from edlab.vol.svi import SVI


def skew_surface():
    s1 = SVI(0.002, 0.04, -0.7, 0.02, 0.08)
    s2 = SVI(0.010, 0.10, -0.7, 0.04, 0.15)
    return SliceSurface(100.0, [0.25, 1.0], [s1, s2], [100.5, 102.0], [0.99, 0.96])


def test_slice_surface_basics():
    flat = SliceSurface(100.0, [0.5, 1.0], [SVI(0.02, 0.0, 0.0, 0.0, 0.1), SVI(0.04, 0.0, 0.0, 0.0, 0.1)], [101.0, 102.0], [0.98, 0.96])
    assert np.allclose(flat.local_vol(np.array([70.0, 100.0, 140.0]), 0.7), 0.2)
    assert np.allclose(flat.local_vol(np.array([90.0]), 0.2), 0.2)
    assert flat.forward(0.5) == pytest.approx(101.0) and flat.forward(0.0) == pytest.approx(100.0)
    assert flat.forward(0.75) == pytest.approx(100 * math.sqrt(101 * 102) / 100, rel=1e-12)
    assert flat.discount(1.5) == pytest.approx(0.96 * (0.96 / 0.98), rel=1e-10)
    s = skew_surface()
    assert s.total_variance(0.0, 0.625) == pytest.approx(0.5 * (s.slices[0].total_variance(0.0) + s.slices[1].total_variance(0.0)))
    lv = s.local_vol(np.array([80.0, 100.0, 120.0]), 0.5)
    assert lv[0] > lv[1] > lv[2]


def test_local_vol_reprices_surface_by_pde_and_mc():
    s = skew_surface()
    T = 1.0
    K = np.array([85.0, 100.0, 115.0])
    target = s.implied_vol(K, T)
    F, DF = float(s.forward(T)), float(s.discount(T))
    r = -math.log(DF) / T
    q = r - math.log(F / 100.0) / T
    Kg, C = dupire_forward_pde(100.0, T, r, q, lambda k, t: s.local_vol(k, t), n_space=500, n_time=200)
    pde = [implied_vol_rational(float(np.interp(k, Kg, C)) / DF, F, k, T) for k in K]
    assert np.max(np.abs(np.array(pde) - target)) < 2.5e-3
    grid = np.linspace(0, T, 201)
    paths = simulate_local_vol_curve(s, grid, 100_000, seed=3)
    ST = paths[:, -1]
    assert np.mean(ST) == pytest.approx(F, rel=2e-3)
    mc = [implied_vol_rational(np.mean(np.maximum(ST - k, 0.0)), F, k, T) for k in K]
    assert np.max(np.abs(np.array(mc) - target)) < 4e-3


def test_andreasen_huge_fits_and_is_arbitrage_free():
    x = np.linspace(0.8, 1.2, 15)
    ah = AndreasenHuge()
    for T in (0.25, 0.5, 1.0):
        v = 0.2 - 0.09 * np.log(x) / math.sqrt(T)
        ah.add_expiry(T, x, v)
        assert np.max(np.abs(ah.implied_vol(x, T) - v)) < 1.5e-3
        c = ah.prices[-1]
        slope = np.diff(c) / np.diff(ah.x)
        assert np.all(slope <= 1e-12) and np.all(slope >= -1 - 1e-12)
        assert np.all(np.diff(slope) >= -1e-10)
    mid = ah.call(np.array([1.0]), 0.75)[0]
    assert ah.call(np.array([1.0]), 0.5)[0] < mid < ah.call(np.array([1.0]), 1.0)[0]
    flat = AndreasenHuge()
    flat.add_expiry(0.5, x, np.full_like(x, 0.2))
    assert np.max(np.abs(flat.implied_vol(x, 0.5) - 0.2)) < 1e-3
    with pytest.raises(ValueError):
        flat.call(np.array([1.0]), 0.6)


def test_normal_sabr():
    F, T = 100.0, 1.0
    assert normal_sabr_vol(F, 100.0, T, 20.0, 0.0, 1e-9) == pytest.approx(20.0)
    K = np.linspace(80, 120, 21)
    v = normal_sabr_vol(F, K, T, 20.0, -0.5, 0.4)
    assert v[0] > v[10] > v[-1]
    assert v[10] == pytest.approx(20.0 * (1 + (2 - 3 * 0.25) / 24 * 0.16))
    p = fit_normal_sabr(F, K, T, v)
    assert p["alpha"] == pytest.approx(20.0, rel=1e-4) and p["rho"] == pytest.approx(-0.5, abs=1e-3) and p["nu"] == pytest.approx(0.4, abs=1e-3)
    assert np.allclose(sabr_backbone([50.0, 100.0], 2.0, 0.5), [2.0 / math.sqrt(50), 0.2])


def test_sabr_monte_carlo_matches_formula_and_bartlett():
    F, T = 100.0, 1.0
    K = np.array([85.0, 100.0, 115.0])
    FT = simulate_sabr(F, T, 0.2, 1.0, -0.6, 0.5, 200, 200_000, seed=1)
    assert np.mean(FT) == pytest.approx(F, rel=1e-3)
    mc = np.array([implied_vol_rational(np.mean(np.maximum(FT - k, 0.0)), F, k, T) for k in K])
    assert np.max(np.abs(mc - obloj(F, K, T, 0.2, 1.0, -0.6, 0.5))) < 3e-3
    FT0 = simulate_sabr(F, T, 0.2, 0.5 * 0 + 1.0, 0.0, 1e-8, 50, 100_000, seed=2)
    assert np.mean(np.maximum(FT0 - 100, 0)) == pytest.approx(black_price(F, 100.0, T, 0.2), rel=1e-2)
    FTb = simulate_sabr(0.03, 1.0, 0.03 * 0.03 ** -0.5 * 0.2, 0.5, 0.0, 0.3, 100, 50_000, seed=4)
    assert np.all(FTb >= 0) and np.mean(FTb) == pytest.approx(0.03, rel=1e-2)
    p0 = {"alpha": 0.2, "beta": 1.0, "rho": 0.0, "nu": 0.5}
    p1 = {"alpha": 0.2, "beta": 1.0, "rho": -0.6, "nu": 0.5}
    d0 = bartlett_delta(F, 100.0, T, p0)
    sticky = (black_price(F * 1.0001, 100, T, obloj(F * 1.0001, 100, T, 0.2, 1, -0.6, 0.5)) - black_price(F * 0.9999, 100, T, obloj(F * 0.9999, 100, T, 0.2, 1, -0.6, 0.5))) / (0.0002 * F)
    d1 = bartlett_delta(F, 100.0, T, p1)
    assert d1 < sticky
    assert d0 == pytest.approx((black_price(F * 1.0001, 100, T, obloj(F * 1.0001, 100, T, 0.2, 1, 0.0, 0.5)) - black_price(F * 0.9999, 100, T, obloj(F * 0.9999, 100, T, 0.2, 1, 0.0, 0.5))) / (0.0002 * F), rel=1e-6)


def test_kou():
    F, T = 100.0, 1.0
    K = np.array([80.0, 100.0, 120.0])
    assert np.allclose(cos_price(cf_kou(0.2, 0.0, 0.5, 10.0, 10.0, T), F, K, T), black_price(F, K, T, 0.2), atol=1e-8)
    vol, lam, p, e1, e2 = 0.15, 2.0, 0.3, 20.0, 8.0
    c = cos_price(cf_kou(vol, lam, p, e1, e2, T), F, K, T, N=512)
    rng = np.random.default_rng(5)
    n = 400_000
    nj = rng.poisson(lam * T, n)
    up = rng.random(n)
    total = np.zeros(n)
    for m in range(1, nj.max() + 1):
        has = nj >= m
        u = rng.random(n) < p
        y = np.where(u, rng.exponential(1 / e1, n), -rng.exponential(1 / e2, n))
        total += np.where(has, y, 0.0)
    comp = lam * (p * e1 / (e1 - 1) + (1 - p) * e2 / (e2 + 1) - 1)
    ST = F * np.exp(-0.5 * vol ** 2 * T - comp * T + vol * math.sqrt(T) * rng.standard_normal(n) + total)
    mc = np.array([np.mean(np.maximum(ST - k, 0)) for k in K])
    assert np.mean(ST) == pytest.approx(F, rel=3e-3)
    assert np.allclose(c, mc, rtol=0.02, atol=0.05)
    puts = cos_price(cf_kou(vol, lam, p, e1, e2, T), F, K, T, kind="put", N=512)
    iv = [implied_vol_rational(x, F, k, T, kind="put") for x, k in zip(puts, K)]
    assert iv[0] > iv[1] > iv[2]
