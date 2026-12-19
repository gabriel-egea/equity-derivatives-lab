import math

import numpy as np
import pytest

from edlab.formulas.black import black_price
from edlab.vol.sabr import fit_sabr, hagan_lognormal, obloj, sabr_density
from edlab.vol.smile_methods import delta_polynomial_vol, fit_delta_polynomial, vanna_volga
from edlab.vol.smoothing import arbitrage_free_calls, arbitrage_violations, fit_svi_arbitrage_free
from edlab.vol.ssvi import SSVI
from edlab.vol.surface_methods import (ESSVI, durrleman_g, fit_essvi, interpolate_total_variance, lee_max_moment_from_slope,
                                       lee_slope_from_moment)
from edlab.vol.svi import SVI

VOGT = SVI(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)


def test_sabr_formulas():
    F, T = 100.0, 1.0
    K = np.array([80.0, 95.0, 100.0, 105.0, 120.0])
    flat = obloj(F, K, T, 0.2, 1.0, 0.0, 1e-6)
    assert np.allclose(flat, 0.2, atol=1e-6)
    h = hagan_lognormal(F, K, T, 0.2, 1.0, -0.5, 0.8)
    o = obloj(F, K, T, 0.2, 1.0, -0.5, 0.8)
    assert abs(h[2] - o[2]) < 1e-10
    assert np.max(np.abs(h - o)) < 0.01
    assert o[0] > o[2] > o[4]
    assert hagan_lognormal(F, 100.0, T, 0.2, 1.0, 0.0, 1e-8) == pytest.approx(0.2, abs=1e-8)


def test_sabr_fit_recovers_and_density_can_go_negative():
    F, T = 100.0, 0.5
    K = np.linspace(70, 130, 25)
    vols = obloj(F, K, T, 0.25, 1.0, -0.6, 1.2)
    p = fit_sabr(F, K, T, vols, beta=1.0)
    assert p["alpha"] == pytest.approx(0.25, abs=1e-4) and p["rho"] == pytest.approx(-0.6, abs=1e-3) and p["nu"] == pytest.approx(1.2, abs=1e-3)
    Kg = np.linspace(1, 300, 3000)
    dens = sabr_density(0.03, np.linspace(0.0005, 0.15, 3000), 20.0, {"alpha": 0.01, "beta": 0.5, "rho": -0.2, "nu": 0.5}, formula=hagan_lognormal)
    assert dens.min() < 0
    good = sabr_density(F, Kg, 0.5, p)
    assert good[100:-100].min() > -1e-6


def test_vanna_volga_reproduces_pillars():
    F, T = 100.0, 0.5
    pillars = ((90.0, 0.25), (100.0, 0.2), (110.0, 0.18))
    v = vanna_volga(F, T, pillars, np.array([90.0, 100.0, 110.0]))
    assert np.allclose(v, [0.25, 0.2, 0.18], atol=1e-8)
    flat = vanna_volga(F, T, ((90.0, 0.2), (100.0, 0.2), (110.0, 0.2)), np.array([80.0, 120.0]))
    assert np.allclose(flat, 0.2, atol=1e-10)
    wing = vanna_volga(F, T, pillars, np.array([80.0]))[0]
    assert wing > 0.25


def test_delta_polynomial():
    F, T = 100.0, 0.25
    K = np.linspace(80, 120, 41)
    smile = 0.2 - 0.4 * np.log(K / F) + 0.8 * np.log(K / F) ** 2
    coef = fit_delta_polynomial(F, K, T, smile, degree=6)
    back = delta_polynomial_vol(F, K, T, coef)
    assert np.max(np.abs(back - smile)) < 3e-3
    flat = fit_delta_polynomial(F, K, T, np.full_like(K, 0.2), degree=2)
    assert np.allclose(delta_polynomial_vol(F, np.array([90.0, 110.0]), T, flat), 0.2, atol=1e-10)


def test_essvi_and_interpolation():
    th = np.array([0.004, 0.01, 0.02, 0.04])
    e = ESSVI(-0.7, -0.7, 1.2, 0.45, th.min(), th.max())
    k = np.linspace(-1, 1, 21)
    assert np.allclose(e.total_variance(k, 0.02), SSVI(-0.7, 1.2, 0.45).total_variance(k, 0.02))
    true = ESSVI(-0.85, -0.55, 1.3, 0.4, th.min(), th.max())
    ks = [np.linspace(-0.4, 0.2, 30) * math.sqrt(t / 0.01) for t in th]
    fit = fit_essvi(ks, [true.total_variance(kk, t) for kk, t in zip(ks, th)], [np.ones_like(kk) for kk in ks], th)
    assert fit.rho0 == pytest.approx(-0.85, abs=0.01) and fit.rho1 == pytest.approx(-0.55, abs=0.01)
    W = [np.array([0.01, 0.02]), np.array([0.03, 0.05])]
    assert np.allclose(interpolate_total_variance(None, 0.5, [0.25, 1.0], W), W[0] + (W[1] - W[0]) / 3)
    assert np.allclose(interpolate_total_variance(None, 0.1, [0.25, 1.0], W), W[0] * 0.4)


def test_durrleman_and_lee():
    k = np.linspace(-1, 1, 11)
    assert np.allclose(durrleman_g(VOGT.total_variance, k), VOGT.durrleman_g(k), atol=1e-5)
    for beta in (0.3, 1.0, 1.7):
        assert lee_slope_from_moment(lee_max_moment_from_slope(beta)) == pytest.approx(beta)
    assert lee_slope_from_moment(0.0) == pytest.approx(2.0)
    assert lee_max_moment_from_slope(2.0) == pytest.approx(0.0)


def test_arbitrage_free_smoothing_removes_violations():
    F, T, df = 100.0, 0.5, 0.98
    K = np.linspace(60, 140, 41)
    C = black_price(F, K, T, 0.25 - 0.3 * np.log(K / F), df)
    noisy = C.copy()
    noisy[20] += 0.6
    noisy[30] -= 0.3
    assert arbitrage_violations(K, noisy, df)["butterfly"] > 0
    clean, res = arbitrage_free_calls(K, noisy, F, df)
    v = arbitrage_violations(K, clean, df)
    assert v == {"vertical": 0, "butterfly": 0}
    assert np.max(np.abs(clean - C)) < 0.6
    assert arbitrage_violations(K, C, df) == {"vertical": 0, "butterfly": 0}
    upper, _ = arbitrage_free_calls(K, C - 0.05, F, df, lower=C)
    assert np.all(upper >= C - 1e-6)


def test_arbitrage_free_svi_fit_on_vogt():
    k = np.linspace(-1.5, 1.5, 61)
    assert VOGT.durrleman_g(k).min() < 0
    fit = fit_svi_arbitrage_free(k, VOGT.total_variance(k))
    assert fit.durrleman_g(np.linspace(-1.5, 1.5, 301)).min() > -1e-4
    assert np.sqrt(np.mean((fit.total_variance(k) - VOGT.total_variance(k)) ** 2)) < 0.01
    b, r = fit.b, fit.rho
    assert b * (1 + abs(r)) <= 2.0
