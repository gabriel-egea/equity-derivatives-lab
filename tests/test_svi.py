import numpy as np
import pytest

from edlab.vol.svi import SVI, black_call_from_svi, fit_svi

TRUE = SVI(a=0.002, b=0.04, rho=-0.7, m=0.03, sigma=0.08)
K_GRID = np.linspace(-0.6, 0.3, 120)


def test_fit_recovers_exact_parameters():
    fit = fit_svi(K_GRID, TRUE.total_variance(K_GRID))
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(fit, name) == pytest.approx(getattr(TRUE, name), rel=1e-5, abs=1e-8), name


def test_fit_is_robust_to_noise():
    rng = np.random.default_rng(3)
    T = 0.26
    vols = TRUE.implied_vol(K_GRID, T) + rng.normal(0, 0.001, K_GRID.size)
    fit = fit_svi(K_GRID, vols ** 2 * T)
    assert np.max(np.abs(fit.implied_vol(K_GRID, T) - TRUE.implied_vol(K_GRID, T))) < 0.002


def test_derivatives_match_finite_differences():
    k, h = np.linspace(-0.5, 0.3, 9), 1e-5
    assert np.allclose(TRUE.dw(k), (TRUE.total_variance(k + h) - TRUE.total_variance(k - h)) / (2 * h), rtol=1e-6)
    assert np.allclose(TRUE.d2w(k), (TRUE.dw(k + h) - TRUE.dw(k - h)) / (2 * h), rtol=1e-6)


def test_density_matches_breeden_litzenberger():
    F, T = 100.0, 0.5
    K = np.linspace(60, 130, 15)
    h = 1e-3
    c2 = (black_call_from_svi(TRUE, F, K + h, T) - 2 * black_call_from_svi(TRUE, F, K, T) + black_call_from_svi(TRUE, F, K - h, T)) / h ** 2
    density_in_k = TRUE.density(np.log(K / F))
    assert np.allclose(c2 * K, density_in_k, rtol=1e-4, atol=1e-8)


def test_density_integrates_to_one():
    k = np.linspace(-4, 3, 40001)
    assert getattr(np, "trapezoid", getattr(np, "trapz", None))(TRUE.density(k), k) == pytest.approx(1.0, abs=1e-4)


def test_known_butterfly_arbitrage_is_detected():
    vogt = SVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    assert vogt.durrleman_g(np.linspace(-1.5, 1.5, 3001)).min() < 0
    assert TRUE.durrleman_g(np.linspace(-1.5, 1.5, 3001)).min() > 0
