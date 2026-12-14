import math

import numpy as np
import pytest

from edlab.formulas.barrier import barrier_price
from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.methods.montecarlo import (brownian_bridge_increments, barrier_mc, control_variate, delta_likelihood_ratio,
                                      delta_pathwise, european_mc, gbm_paths, normals)

S, K, T, r, vol, q = 100.0, 105.0, 1.0, 0.05, 0.25, 0.02
REF = bsm_price(S, K, T, r, vol, q)


@pytest.mark.parametrize("kw", [{}, {"antithetic": True}, {"control": True}])
def test_european_price_inside_confidence_interval(kw):
    res = european_mc(S, K, T, r, vol, q, n_paths=400_000, seed=1, **kw)
    assert abs(res.price - REF) < 3.5 * res.std_error


def test_antithetic_and_control_variates_reduce_error():
    plain = european_mc(S, K, T, r, vol, q, n_paths=200_000, seed=2)
    anti = european_mc(S, K, T, r, vol, q, n_paths=200_000, seed=2, antithetic=True)
    cv = european_mc(S, K, T, r, vol, q, n_paths=200_000, seed=2, control=True)
    assert anti.std_error < 0.9 * plain.std_error
    assert cv.std_error < 0.5 * plain.std_error


def test_control_variate_variance_follows_one_minus_rho_squared():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(500_000)
    y = 2.0 * x + rng.standard_normal(500_000)
    res, beta = control_variate(y, [x], [0.0])
    rho = 2.0 / math.sqrt(5.0)
    assert beta[0] == pytest.approx(2.0, abs=0.01)
    assert res.std_error == pytest.approx(math.sqrt(5.0 * (1 - rho * rho) / 500_000), rel=0.02)


def test_sobol_beats_pseudo_random_at_equal_paths():
    n = 2 ** 14
    errs_mc = [abs(european_mc(S, K, T, r, vol, q, n_paths=n, seed=s).price - REF) for s in range(20)]
    errs_qmc = [abs(european_mc(S, K, T, r, vol, q, n_paths=n, seed=s, sobol=True).price - REF) for s in range(20)]
    assert np.sqrt(np.mean(np.square(errs_qmc))) < 0.2 * np.sqrt(np.mean(np.square(errs_mc)))


def test_brownian_bridge_has_brownian_covariance():
    z = normals(200_000, 8, seed=3)
    W = np.cumsum(brownian_bridge_increments(z), axis=1)
    cov = np.cov(W.T)
    expected = np.minimum.outer(np.arange(1, 9), np.arange(1, 9))
    assert np.allclose(cov, expected, atol=0.08)


def test_euler_strong_order_half_milstein_order_one():
    z = normals(20_000, 256, seed=4)
    exact = gbm_paths(S, r, q, 0.5, T, z)[:, -1]
    errs = {}
    for scheme in ("euler", "milstein"):
        errs[scheme] = []
        for m in (16, 64, 256):
            zc = z.reshape(20_000, m, 256 // m).sum(axis=2) / math.sqrt(256 // m)
            errs[scheme].append(np.mean(np.abs(gbm_paths(S, r, q, 0.5, T, zc, scheme)[:, -1] - exact)))
    euler_order = math.log(errs["euler"][0] / errs["euler"][2]) / math.log(16)
    milstein_order = math.log(errs["milstein"][0] / errs["milstein"][2]) / math.log(16)
    assert 0.35 < euler_order < 0.65
    assert 0.85 < milstein_order < 1.15


def test_pathwise_and_likelihood_ratio_deltas():
    ref = bsm_greeks(S, K, T, r, vol, q)["delta"]
    pw = delta_pathwise(S, K, T, r, vol, q, n_paths=400_000, seed=6)
    lr = delta_likelihood_ratio(S, K, T, r, vol, q, n_paths=400_000, seed=6)
    assert abs(pw.price - ref) < 3.5 * pw.std_error
    assert abs(lr.price - ref) < 3.5 * lr.std_error
    assert pw.std_error < lr.std_error


def test_likelihood_ratio_prices_a_digital_delta():
    d = (math.log(S / K) + (r - q - 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    ref = math.exp(-r * T) * math.exp(-0.5 * d * d) / math.sqrt(2 * math.pi) / (S * vol * math.sqrt(T))
    lr = delta_likelihood_ratio(S, K, T, r, vol, q, n_paths=400_000, seed=7, payoff="digital")
    assert abs(lr.price - ref) < 3.5 * lr.std_error


@pytest.mark.parametrize("barrier,H", [("up-and-out", 130.0), ("down-and-out", 85.0), ("down-and-in", 85.0)])
def test_discrete_barrier_corrections_converge_to_continuous_formula(barrier, H):
    kind = "call" if barrier.startswith("up") else "put"
    ref = barrier_price(S, 100.0, H, T, r, vol, q, kind, barrier)
    raw = barrier_mc(S, 100.0, H, T, r, vol, q, kind, barrier, n_paths=200_000, n_steps=50, seed=8)
    bgk = barrier_mc(S, 100.0, H, T, r, vol, q, kind, barrier, n_paths=200_000, n_steps=50, seed=8, correction="bgk")
    bridge = barrier_mc(S, 100.0, H, T, r, vol, q, kind, barrier, n_paths=200_000, n_steps=50, seed=8, correction="bridge")
    assert abs(bridge.price - ref) < 4 * bridge.std_error
    assert abs(bgk.price - ref) < abs(raw.price - ref)
    assert abs(raw.price - ref) > 4 * raw.std_error
