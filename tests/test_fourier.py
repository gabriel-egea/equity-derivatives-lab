import math
import warnings

import numpy as np
import pytest
from scipy.stats import poisson

from edlab.formulas.black import black_price, bsm_price
from edlab.methods.fourier import (cf_bates, cf_black, cf_cgmy, cf_heston, cf_merton, cf_nig, cf_variance_gamma, cos_price,
                                   cumulants, fft_price, lewis_price)

warnings.filterwarnings("ignore")
K = np.array([70.0, 85.0, 100.0, 115.0, 140.0])


@pytest.mark.parametrize("method", ["cos", "lewis", "fft"])
def test_black_scholes_characteristic_function(method):
    phi = cf_black(0.25, 0.75)
    price = {"cos": lambda: cos_price(phi, 100.0, K, 0.75, 0.97),
             "lewis": lambda: lewis_price(phi, 100.0, K, 0.75, 0.97),
             "fft": lambda: fft_price(phi, 100.0, K, 0.75, 0.97)}[method]()
    tol = 1e-3 if method == "fft" else 1e-9
    assert np.allclose(price, black_price(100.0, K, 0.75, 0.25, 0.97), atol=tol)


@pytest.mark.parametrize("phi", [cf_black(0.2, 1.0), cf_merton(0.15, 0.5, -0.1, 0.15, 1.0), cf_variance_gamma(0.12, 0.2, -0.14, 1.0),
                                 cf_nig(15.0, -5.0, 0.5, 1.0), cf_cgmy(1.0, 5.0, 5.0, 0.5, 1.0), cf_heston(2.0, 0.04, 0.5, -0.7, 0.03, 1.0),
                                 cf_bates(2.0, 0.04, 0.5, -0.7, 0.03, 0.3, -0.1, 0.1, 1.0)])
def test_martingale_and_normalization(phi):
    assert abs(phi(np.array([0.0]))[0] - 1.0) < 1e-12
    assert abs(phi(np.array([-1j]))[0] - 1.0) < 1e-10


def test_cumulants_of_black():
    c1, c2, c4 = cumulants(cf_black(0.3, 2.0))
    assert c1 == pytest.approx(-0.09, abs=1e-6)
    assert c2 == pytest.approx(0.18, abs=1e-5)
    assert abs(c4) < 1e-2


def test_heston_fang_oosterlee_benchmark():
    phi = cf_heston(1.5768, 0.0398, 0.5751, -0.5711, 0.0175, 1.0)
    ref = 5.785155450
    assert cos_price(phi, 100.0, [100.0], 1.0, N=256)[0] == pytest.approx(ref, abs=1e-6)
    assert lewis_price(phi, 100.0, [100.0], 1.0)[0] == pytest.approx(ref, abs=1e-6)
    assert fft_price(phi, 100.0, [100.0], 1.0)[0] == pytest.approx(ref, abs=1e-4)


def test_variance_gamma_benchmark():
    r, T = 0.1, 0.1
    phi = cf_variance_gamma(0.12, 0.2, -0.14, T)
    F, df = 100.0 * math.exp(r * T), math.exp(-r * T)
    assert lewis_price(phi, F, [90.0], T, df)[0] == pytest.approx(10.993703187, abs=1e-6)
    assert cos_price(phi, F, [90.0], T, df, N=1024)[0] == pytest.approx(10.993703187, abs=5e-5)


def test_cgmy_benchmark():
    r, T = 0.1, 1.0
    phi = cf_cgmy(1.0, 5.0, 5.0, 0.5, T)
    F, df = 100.0 * math.exp(r * T), math.exp(-r * T)
    assert cos_price(phi, F, [100.0], T, df)[0] == pytest.approx(19.812948843, abs=1e-6)


def test_merton_matches_poisson_series():
    vol, lam, mu, sj, T, r = 0.15, 0.8, -0.08, 0.12, 0.5, 0.03
    S, df = 100.0, math.exp(-r * T)
    F = S / df
    kbar = math.exp(mu + 0.5 * sj ** 2) - 1.0
    series = 0.0
    for n in range(60):
        vn = math.sqrt(vol ** 2 + n * sj ** 2 / T)
        Fn = F * math.exp(-lam * kbar * T + n * (mu + 0.5 * sj ** 2))
        series += poisson.pmf(n, lam * T) * black_price(Fn, K, T, vn, df)
    assert np.allclose(cos_price(cf_merton(vol, lam, mu, sj, T), F, K, T, df), series, atol=1e-8)


def test_heston_without_vol_of_vol_is_black_with_integrated_variance():
    kappa, theta, v0, T = 1.5, 0.05, 0.02, 1.0
    var = theta * T + (v0 - theta) * (1 - math.exp(-kappa * T)) / kappa
    phi = cf_heston(kappa, theta, 1e-3, 0.0, v0, T)
    assert np.allclose(cos_price(phi, 100.0, K, T), black_price(100.0, K, T, math.sqrt(var / T)), atol=1e-5)


def test_put_call_parity_and_methods_agree_on_bates():
    phi = cf_bates(2.0, 0.04, 0.6, -0.7, 0.03, 0.3, -0.12, 0.1, 0.5)
    F, df = 102.0, 0.98
    c = cos_price(phi, F, K, 0.5, df)
    p = cos_price(phi, F, K, 0.5, df, kind="put")
    assert np.allclose(c - p, df * (F - K), atol=1e-10)
    assert np.allclose(c, lewis_price(phi, F, K, 0.5, df), atol=1e-6)
    assert np.allclose(c, fft_price(phi, F, K, 0.5, df), atol=2e-3)


def test_negative_rho_creates_put_skew():
    from edlab.vol.implied import implied_vol_black
    phi = cf_heston(2.0, 0.04, 0.8, -0.8, 0.04, 0.5)
    c = cos_price(phi, 100.0, np.array([80.0, 120.0]), 0.5)
    v = [implied_vol_black(x, 100.0, k, 0.5) for x, k in zip(c, (80.0, 120.0))]
    assert v[0] > v[1] + 0.03
