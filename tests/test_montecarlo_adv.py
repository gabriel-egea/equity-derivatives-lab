import math

import numpy as np
import pytest

from edlab.formulas.black import bsm_price
from edlab.methods.fourier import cf_heston, cos_price
from edlab.methods.montecarlo_adv import (andersen_broadie_upper, clip_and_rescale, gbm_paths_matrix, heston_conditional_call,
                                          heston_paths, importance_sampled_put, longstaff_schwartz_apply, longstaff_schwartz_fit,
                                          moment_matched_normals, nearest_correlation, stratified_normals)
from edlab.methods.pde import black_scholes_pde

H = (2.0, 0.04, 0.6, -0.7, 0.04)
STRIKES = np.array([90.0, 100.0, 110.0])


def cos_ref(T=1.0, r=0.03):
    k, th, xi, rho, v0 = H
    return cos_price(cf_heston(k, th, xi, rho, v0, T), 100 * math.exp(r * T), STRIKES, T, math.exp(-r * T), N=512)


def mc_calls(S, r=0.03, T=1.0):
    return np.array([math.exp(-r * T) * np.maximum(S - k, 0).mean() for k in STRIKES])


def test_qe_is_accurate_with_few_steps_and_beats_full_truncation():
    ref = cos_ref()
    k, th, xi, rho, v0 = H
    qe = mc_calls(heston_paths(100.0, v0, k, th, xi, rho, 0.03, 1.0, 4, 200_000, scheme="qe", seed=1)[0])
    ft = mc_calls(heston_paths(100.0, v0, k, th, xi, rho, 0.03, 1.0, 4, 200_000, scheme="full_truncation", seed=1)[0])
    assert np.max(np.abs(qe - ref)) < 0.06
    assert np.max(np.abs(ft - ref)) > 5 * np.max(np.abs(qe - ref))
    ft64 = mc_calls(heston_paths(100.0, v0, k, th, xi, rho, 0.03, 1.0, 64, 200_000, scheme="full_truncation", seed=1)[0])
    assert np.max(np.abs(ft64 - ref)) < 0.08


def test_qe_variance_stays_non_negative_and_mean_reverts():
    k, th, xi, rho, v0 = 3.0, 0.04, 1.5, -0.8, 0.09
    S, v, iv = heston_paths(100.0, v0, k, th, xi, rho, 0.0, 2.0, 50, 100_000, seed=2)
    assert v.min() >= 0
    assert v.mean() == pytest.approx(th + (v0 - th) * math.exp(-k * 2.0), rel=0.03)
    assert math.exp(0) * S.mean() == pytest.approx(100.0, rel=0.01)


def test_conditional_monte_carlo_is_unbiased_and_less_noisy():
    k, th, xi, rho, v0 = H
    S, v, iv = heston_paths(100.0, v0, k, th, xi, rho, 0.03, 1.0, 64, 40_000, seed=3)
    cond = heston_conditional_call(100.0, STRIKES, v0, k, th, xi, rho, 0.03, 1.0, v, iv)
    plain = np.array([math.exp(-0.03) * np.maximum(S - kk, 0) for kk in STRIKES])
    se = cond.std(axis=1) / math.sqrt(cond.shape[1])
    assert np.all(np.abs(cond.mean(axis=1) - cos_ref()) < 4 * se + 0.03)
    assert np.all(cond.std(axis=1) < 0.8 * plain.std(axis=1))


def test_longstaff_schwartz_close_to_pde_and_bounds_bracket_bermudan():
    paths = gbm_paths_matrix(100.0, 0.05, 0.0, 0.2, 1.0, 50, 100_000, seed=3)
    _, coefs = longstaff_schwartz_fit(paths, 100.0, 0.05, 1 / 50)
    fresh = longstaff_schwartz_apply(gbm_paths_matrix(100.0, 0.05, 0.0, 0.2, 1.0, 50, 100_000, seed=4), 100.0, 0.05, 1 / 50, coefs)
    pde = black_scholes_pde(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", american=True, n_space=400, n_time=400).price
    assert fresh.mean() == pytest.approx(pde, abs=0.06)
    assert fresh.mean() < pde + 3 * fresh.std() / math.sqrt(len(fresh))
    paths = gbm_paths_matrix(100.0, 0.05, 0.0, 0.2, 1.0, 8, 60_000, seed=5)
    _, coefs = longstaff_schwartz_fit(paths, 100.0, 0.05, 1 / 8)
    lower = longstaff_schwartz_apply(gbm_paths_matrix(100.0, 0.05, 0.0, 0.2, 1.0, 8, 60_000, seed=6), 100.0, 0.05, 1 / 8, coefs).mean()
    upper, se = andersen_broadie_upper(100.0, 100.0, 0.05, 0.0, 0.2, 1.0, 8, coefs, n_outer=150, n_inner=80)
    euro = float(bsm_price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put"))
    assert euro < lower < upper + 3 * se
    assert upper - lower < 0.25


def test_nearest_correlation():
    A = np.array([[1.0, 0.9, 0.7], [0.9, 1.0, -0.4], [0.7, -0.4, 1.0]])
    assert np.linalg.eigvalsh(A).min() < 0
    X = nearest_correlation(A)
    assert np.linalg.eigvalsh(X).min() > -1e-9
    assert np.allclose(np.diag(X), 1.0)
    assert np.allclose(X, X.T)
    assert np.linalg.norm(X - A) < np.linalg.norm(clip_and_rescale(A) - A)
    higham = nearest_correlation(np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]))
    assert higham[0, 1] == pytest.approx(0.7607, abs=1e-4)
    assert higham[0, 2] == pytest.approx(0.1573, abs=1e-4)
    good = np.array([[1.0, 0.3], [0.3, 1.0]])
    assert np.allclose(nearest_correlation(good), good)


def test_importance_sampling_unbiased_and_efficient():
    exact = float(bsm_price(100.0, 60.0, 0.25, 0.03, 0.3, 0.0, "put"))
    is_price, is_se = importance_sampled_put(100.0, 60.0, 0.25, 0.03, 0.3, n=200_000, seed=1)
    plain_price, plain_se = importance_sampled_put(100.0, 60.0, 0.25, 0.03, 0.3, n=200_000, shift=0.0, seed=1)
    assert is_price == pytest.approx(exact, abs=4 * is_se)
    assert plain_se > 10 * is_se


def test_stratified_and_moment_matched():
    z = moment_matched_normals(1001, seed=2)
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1) < 1e-12
    errs_s, errs_p = [], []
    exact = float(bsm_price(100.0, 100.0, 1.0, 0.0, 0.2))
    for s in range(30):
        for z, bucket in ((stratified_normals(2000, seed=s), errs_s), (np.random.default_rng(s).standard_normal(2000), errs_p)):
            ST = 100.0 * np.exp(-0.02 + 0.2 * z)
            bucket.append(np.maximum(ST - 100.0, 0).mean() - exact)
    assert np.std(errs_s) < 0.1 * np.std(errs_p)
