import math
import time

import numpy as np
import pytest

from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.methods.aad import Tape, asian_mc_aad, asian_mc_price, black_scholes_aad, cumsum, exp, log, mean, norm_cdf, relu, sqrt, total
from edlab.methods.broadie_kaya import (broadie_kaya_terminal, conditional_mean_integrated_variance, heston_euler_terminal,
                                        integrated_variance_cf, sample_integrated_variance)
from edlab.methods.fourier import carr_madan_fft, carr_madan_frft, cf_heston, cos_price, frft
from edlab.methods.heston_adi import HestonADI
from edlab.methods.pde import black_scholes_pde, brennan_schwartz


def test_brennan_schwartz_and_ikonen_toivanen():
    ref = black_scholes_pde(100, 100, 1.0, 0.05, 0.2, 0.0, "put", american=True, n_space=400, n_time=200, american_method="psor").price
    bs = black_scholes_pde(100, 100, 1.0, 0.05, 0.2, 0.0, "put", american=True, n_space=400, n_time=200, american_method="brennan_schwartz").price
    it = black_scholes_pde(100, 100, 1.0, 0.05, 0.2, 0.0, "put", american=True, n_space=400, n_time=200, american_method="ikonen_toivanen").price
    assert bs == pytest.approx(ref, abs=1e-6)
    assert it == pytest.approx(ref, abs=2e-3)
    c_ref = black_scholes_pde(100, 100, 1.0, 0.02, 0.3, 0.06, "call", american=True, american_method="penalty").price
    c_bs = black_scholes_pde(100, 100, 1.0, 0.02, 0.3, 0.06, "call", american=True, american_method="brennan_schwartz").price
    assert c_bs == pytest.approx(c_ref, abs=1e-6)
    assert c_bs > float(bsm_price(100, 100, 1.0, 0.02, 0.3, 0.06, "call")) + 0.05
    ab = np.zeros((3, 4))
    ab[1] = 2.0
    ab[0, 1:] = -1.0
    ab[2, :-1] = -1.0
    rhs = np.array([1.0, 0.0, 0.0, 1.0])
    assert np.allclose(brennan_schwartz(ab, rhs, np.full(4, -10.0)), np.linalg.solve(np.diag([2.0] * 4) + np.diag([-1.0] * 3, 1) + np.diag([-1.0] * 3, -1), rhs))
    x = brennan_schwartz(ab, rhs, np.array([3.0, 2.0, 0.0, 0.0]))
    assert np.all(x >= [3.0, 2.0, 0.0, 0.0])
    it_coarse = black_scholes_pde(100, 100, 1.0, 0.05, 0.2, 0.0, "put", american=True, n_space=400, n_time=50, american_method="ikonen_toivanen").price
    assert abs(it_coarse - ref) > abs(it - ref)


@pytest.mark.parametrize("scheme", ["douglas", "cs", "mcs", "hv"])
def test_heston_adi_converges_to_cos(scheme):
    p = dict(kappa=1.5, theta=0.04, xi=0.3, rho=-0.9)
    T, r = 1.0, 0.025
    ref = cos_price(cf_heston(p["kappa"], p["theta"], p["xi"], p["rho"], 0.04, T), 100 * math.exp(r * T), np.array([100.0]), T, math.exp(-r * T), N=2048)[0]
    errs = []
    for m1, m2, n in ((50, 25, 25), (100, 50, 50)):
        h = HestonADI(100.0, T, r, 0.0, **p, m1=m1, m2=m2)
        h.solve(n, scheme)
        errs.append(abs(h.price(100.0, 0.04) - ref))
    assert errs[1] < 8e-3 and errs[1] < errs[0] / 2.5
    g = h.greeks(100.0, 0.04)
    assert 0.5 < g["delta"] < 0.8 and g["gamma"] > 0 and g["dv"] > 0


def test_broadie_kaya_integrated_variance_and_prices():
    k, th, xi, T = 1.5, 0.04, 0.3, 1.0
    phi = integrated_variance_cf(np.array([0.0]), np.array([0.04]), np.array([0.04]), T, k, th, xi)
    assert phi[0, 0] == pytest.approx(1.0)
    m = conditional_mean_integrated_variance(np.array([0.02, 0.08]), np.array([0.02, 0.08]), T, k, th, xi)
    assert 0.02 < m[0] < 0.04 < m[1] < 0.08
    rng = np.random.default_rng(0)
    I = sample_integrated_variance(np.full(4000, 0.04), np.full(4000, 0.04), T, k, th, xi, rng)
    mu = conditional_mean_integrated_variance(np.array([0.04]), np.array([0.04]), T, k, th, xi)[0]
    assert I.mean() == pytest.approx(mu, rel=0.02)
    assert np.all(I > 0)
    p = dict(kappa=4.27, theta=0.0598, xi=1.44, rho=-0.77, v0=0.0526)
    K = np.array([90.0, 100.0, 110.0])
    ref = cos_price(cf_heston(p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"], T), 100.0, K, T, N=2048)
    ST, vT, Iv = broadie_kaya_terminal(100.0, T, 0.0, 0.0, **p, n_paths=12000, seed=3)
    bk = np.array([np.mean(np.maximum(ST - x, 0)) for x in K])
    se = np.array([np.std(np.maximum(ST - x, 0)) for x in K]) / math.sqrt(len(ST))
    assert np.all(np.abs(bk - ref) < 3.5 * se)
    SE = heston_euler_terminal(100.0, T, 0.0, 0.0, **p, n_steps=12, n_paths=200_000, seed=4)
    assert np.mean(np.maximum(SE - 100, 0)) - ref[1] > 0.3


def test_aad_black_scholes_and_primitives():
    price, g = black_scholes_aad(100, 105, 0.5, 0.03, 0.01, 0.25)
    ref = bsm_greeks(100, 105, 0.5, 0.03, 0.25, 0.01)
    assert price == pytest.approx(ref["price"], rel=1e-12)
    for a, b in (("delta", "delta"), ("vega", "vega"), ("rho", "rho"), ("dq", "epsilon"), ("theta_per_year", "theta")):
        assert g[a] == pytest.approx(ref[b], rel=1e-10)
    pp, gp = black_scholes_aad(100, 95, 0.5, 0.03, 0.01, 0.25, "put")
    refp = bsm_greeks(100, 95, 0.5, 0.03, 0.25, 0.01, "put")
    assert gp["delta"] == pytest.approx(refp["delta"], rel=1e-10) and gp["vega"] == pytest.approx(refp["vega"], rel=1e-10)
    tape = Tape()
    x = tape.var(np.array([1.0, 2.0, 3.0]))
    y = total(cumsum(x * x) / 2.0 + sqrt(x) - log(x) + 3.0 - x[1] * 1.0)
    gx, = tape.gradient(y, [x])
    assert np.allclose(gx, [3 * 1 + 0.5 - 1.0, 2 * 2 + 0.5 / math.sqrt(2) - 0.5 - 3.0, 1 * 3 + 0.5 / math.sqrt(3) - 1 / 3])
    tape = Tape()
    z = tape.var(np.array([-1.0, 0.5]))
    out = mean(relu(z) + norm_cdf(z) + exp(-z) + 1.0 / (2.0 - z) - (-z) ** 2)
    gz, = tape.gradient(out, [z])
    d = lambda a: (a > 0) + math.exp(-a * a / 2) / math.sqrt(2 * math.pi) - math.exp(-a) + 1 / (2 - a) ** 2 - 2 * a
    assert np.allclose(gz, [0.5 * d(-1.0), 0.5 * d(0.5)])


def test_aad_monte_carlo_bucket_vegas_match_bumps():
    vols = np.linspace(0.25, 0.18, 6)
    sb = np.repeat(np.arange(6), 10)
    dt = 1 / 60
    p, g = asian_mc_aad(100.0, 0.04, 0.01, vols, sb, dt, 100.0, 40_000, seed=1, fixing_every=10)
    assert p == pytest.approx(asian_mc_price(100.0, 0.04, 0.01, vols, sb, dt, 100.0, 40_000, seed=1, fixing_every=10), rel=1e-12)
    for i in range(6):
        up, dn = vols.copy(), vols.copy()
        up[i] += 1e-5
        dn[i] -= 1e-5
        fd = (asian_mc_price(100.0, 0.04, 0.01, up, sb, dt, 100.0, 40_000, seed=1, fixing_every=10) - asian_mc_price(100.0, 0.04, 0.01, dn, sb, dt, 100.0, 40_000, seed=1, fixing_every=10)) / 2e-5
        assert g["bucket_vegas"][i] == pytest.approx(fd, rel=1e-4)
    h = 1e-3
    fd_d = (asian_mc_price(100.0 + h, 0.04, 0.01, vols, sb, dt, 100.0, 40_000, seed=1, fixing_every=10) - asian_mc_price(100.0 - h, 0.04, 0.01, vols, sb, dt, 100.0, 40_000, seed=1, fixing_every=10)) / (2 * h)
    assert g["delta"] == pytest.approx(fd_d, rel=1e-4)
    fd_r = (asian_mc_price(100.0, 0.04 + 1e-6, 0.01, vols, sb, dt, 100.0, 40_000, seed=1, fixing_every=10) - asian_mc_price(100.0, 0.04 - 1e-6, 0.01, vols, sb, dt, 100.0, 40_000, seed=1, fixing_every=10)) / 2e-6
    assert g["rho"] == pytest.approx(fd_r, rel=1e-4)
    assert np.all(np.diff(g["bucket_vegas"]) < 0)


def test_fractional_fft():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(32) + 1j * rng.standard_normal(32)
    j = np.arange(32)
    for a in (1 / 32, 0.0071, 0.4):
        direct = np.array([np.sum(x * np.exp(-2j * np.pi * a * j * k)) for k in j])
        assert np.allclose(frft(x, a), direct, atol=1e-11)
    assert np.allclose(frft(x, 1 / 32), np.fft.fft(x))
    phi = cf_heston(1.5, 0.04, 0.3, -0.9, 0.04, 1.0)
    K = np.linspace(70, 130, 61)
    ref = cos_price(phi, 100.0, K, 1.0, N=4096)
    st, c = carr_madan_frft(phi, 100.0, 1.0, N=128, eta=0.25, k_min=math.log(0.6), k_max=math.log(1.4))
    e_frft = np.max(np.abs(np.interp(np.log(K), np.log(st), c) - ref))
    st2, c2 = carr_madan_fft(phi, 100.0, 1.0, N=128, eta=0.25)
    e_fft = np.max(np.abs(np.interp(np.log(K), np.log(st2), c2) - ref))
    assert e_frft < 0.01 < e_fft / 50
    assert st[0] == pytest.approx(60.0) and st[-1] == pytest.approx(140.0)
