import math

import numpy as np
import pytest

from edlab.analytics.realized import (Garch11, close_to_close, ewma_variance, fit_garch11, fit_har, garman_klass_daily,
                                      parkinson_daily, rogers_satchell_daily, rolling_vol, yang_zhang)


def simulate_ohlc(n_days, sigma, steps=390, gap_share=0.0, drift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    dt = 1.0 / (252 * steps)
    intraday = sigma * math.sqrt(1 - gap_share)
    gap = sigma * math.sqrt(gap_share / 252)
    o, h, l, c = (np.empty(n_days) for _ in range(4))
    prev = 100.0
    for d in range(n_days):
        open_ = prev * math.exp(gap * rng.standard_normal())
        path = open_ * np.exp(np.cumsum((drift - 0.5 * intraday ** 2) * dt + intraday * math.sqrt(dt) * rng.standard_normal(steps)))
        path = np.concatenate([[open_], path])
        o[d], h[d], l[d], c[d] = open_, path.max(), path.min(), path[-1]
        prev = c[d]
    return o, h, l, c


@pytest.fixture(scope="module")
def ohlc():
    return simulate_ohlc(3000, 0.2, seed=1)


def test_all_estimators_recover_the_true_vol_without_overnight_gaps(ohlc):
    o, h, l, c = ohlc
    w = 2999
    assert close_to_close(c, w)[-1] == pytest.approx(0.2, rel=0.04)
    for daily in (parkinson_daily(h, l), garman_klass_daily(o, h, l, c), rogers_satchell_daily(o, h, l, c)):
        assert rolling_vol(daily, 3000)[-1] == pytest.approx(0.2, rel=0.06)
    assert yang_zhang(o, h, l, c, w)[-1] == pytest.approx(0.2, rel=0.06)


def test_discrete_sampling_biases_range_estimators_down():
    coarse = simulate_ohlc(3000, 0.2, steps=390, seed=1)
    fine = simulate_ohlc(3000, 0.2, steps=5000, seed=1)
    pk_coarse = rolling_vol(parkinson_daily(coarse[1], coarse[2]), 3000)[-1]
    pk_fine = rolling_vol(parkinson_daily(fine[1], fine[2]), 3000)[-1]
    assert pk_coarse < pk_fine < 0.2


def test_range_estimators_are_more_efficient_than_close_to_close(ohlc):
    o, h, l, c = ohlc
    cc = close_to_close(c, 21)[30:]
    pk = rolling_vol(parkinson_daily(h, l), 21)[30:]
    gk = rolling_vol(garman_klass_daily(o, h, l, c), 21)[30:]
    assert np.nanstd(pk) < 0.75 * np.nanstd(cc)
    assert np.nanstd(gk) < 0.75 * np.nanstd(cc)


def test_only_yang_zhang_handles_overnight_gaps():
    o, h, l, c = simulate_ohlc(3000, 0.2, gap_share=0.3, seed=2)
    assert rolling_vol(parkinson_daily(h, l), 3000)[-1] < 0.9 * 0.2
    assert yang_zhang(o, h, l, c, 2999)[-1] == pytest.approx(0.2, rel=0.05)


def test_ewma_recursion():
    r = np.array([0.01, -0.02, 0.015, 0.0, 0.03])
    v = ewma_variance(r, 0.9, init=1e-4)
    assert v[1] == pytest.approx(0.9e-4 + 0.1 * 1e-4)
    assert v[2] == pytest.approx(0.9 * v[1] + 0.1 * 4e-4)


def test_garch_recovers_parameters():
    true = Garch11(omega=2e-6, alpha=0.08, beta=0.9)
    rng = np.random.default_rng(3)
    n = 20000
    r = np.empty(n)
    h = true.long_run_variance
    for t in range(n):
        r[t] = math.sqrt(h) * rng.standard_normal()
        h = true.omega + true.alpha * r[t] ** 2 + true.beta * h
    fit = fit_garch11(r)
    assert fit.alpha == pytest.approx(0.08, abs=0.015)
    assert fit.beta == pytest.approx(0.9, abs=0.02)
    assert fit.long_run_variance == pytest.approx(true.long_run_variance, rel=0.15)


def test_garch_forecast_mean_reverts():
    g = Garch11(omega=2e-6, alpha=0.08, beta=0.9)
    assert g.forecast_average_variance(g.long_run_variance, 50) == pytest.approx(g.long_run_variance)
    high = g.forecast_average_variance(4 * g.long_run_variance, 250)
    assert g.long_run_variance < high < 4 * g.long_run_variance


def test_har_recovers_coefficients():
    rng = np.random.default_rng(4)
    n = 30000
    rv = np.full(n, 1e-4)
    for t in range(22, n - 1):
        rv[t + 1] = 1e-5 + 0.3 * rv[t] + 0.35 * rv[t - 4:t + 1].mean() + 0.25 * rv[t - 21:t + 1].mean()
        rv[t + 1] *= math.exp(0.3 * rng.standard_normal() - 0.045)
    fit = fit_har(rv[100:])
    assert fit.daily == pytest.approx(0.3, abs=0.05)
    assert fit.weekly == pytest.approx(0.35, abs=0.08)
    assert fit.monthly == pytest.approx(0.25, abs=0.08)
