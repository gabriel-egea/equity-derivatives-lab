import math

import numpy as np
import pytest

from edlab.formulas.barrier import barrier_price
from edlab.formulas.black import bsm_price
from edlab.formulas.exotics import one_touch
from edlab.methods.fourier import cf_bates, cos_price
from edlab.exotics.models import SSVISurface, simulate_bates, simulate_black, simulate_local_vol, time_grid
from edlab.exotics.products import (autocallable, barrier_reverse_convertible, capital_protected_note, cliquet,
                                    down_and_out_put, expected_life, forward_start_call, one_touch_down, solve_linear_parameter)
from edlab.vol.ssvi import SSVI

S0, R, Q = 100.0, 0.04, 0.01


def mc(x):
    return x.mean(), x.std() / math.sqrt(len(x))


def test_black_engine_vanilla_and_forward_start():
    grid = time_grid(1.0, 52, extra=[0.5])
    p = simulate_black(S0, R, Q, 0.2, grid, 200_000, seed=1)
    v, se = mc(math.exp(-R) * np.maximum(p[:, -1] - 100.0, 0))
    assert v == pytest.approx(float(bsm_price(S0, 100.0, 1.0, R, 0.2, Q)), abs=4 * se)
    f, se = mc(forward_start_call(p, grid, 0.5, R))
    assert f == pytest.approx(math.exp(-R * 0.5) * float(bsm_price(1.0, 1.0, 0.5, R, 0.2, Q)), abs=4 * se)


def test_barrier_products_under_black_daily_monitoring():
    grid = time_grid(1.0, 252)
    p = simulate_black(S0, R, Q, 0.25, grid, 100_000, seed=2)
    shift = math.exp(-0.5826 * 0.25 * math.sqrt(1 / 252))
    v, se = mc(down_and_out_put(p, grid, 100.0, 80.0, R))
    assert v == pytest.approx(barrier_price(S0, 100.0, 80.0 * shift, 1.0, R, 0.25, Q, "put", "down-and-out"), abs=4 * se + 0.03)
    t, se = mc(one_touch_down(p, grid, 80.0, R))
    assert t == pytest.approx(one_touch(S0, 80.0 * shift, 1.0, R, 0.25, Q), abs=4 * se + 0.005)


def test_ssvi_surface_and_local_vol():
    flat = SSVISurface(SSVI(0.0, 1e-8, 0.5), [0.5, 1.0], [0.02, 0.04], S0, R, Q)
    assert flat.implied_vol(110.0, 0.5) == pytest.approx(0.2, abs=1e-6)
    assert np.allclose(flat.local_vol(np.array([80.0, 100.0, 130.0]), 0.7), 0.2, atol=1e-3)
    s = SSVISurface(SSVI(-0.7, 1.2, 0.45), [0.25, 0.5, 1.0], [0.01, 0.02, 0.04], S0, R, Q)
    assert float(s.implied_vol(s.forward(0.5), 0.5)) == pytest.approx(0.2, abs=1e-8)
    lv = s.local_vol(np.array([80.0, 100.0, 120.0]), 0.5)
    assert lv[0] > lv[1] > lv[2]
    grid = time_grid(1.0, 100)
    p = simulate_local_vol(s, grid, 100_000, seed=3)
    for K in (80.0, 100.0, 115.0):
        mkt = float(bsm_price(S0, K, 1.0, R, float(s.implied_vol(K, 1.0)), Q))
        model, se = mc(math.exp(-R) * np.maximum(p[:, -1] - K, 0))
        assert model == pytest.approx(mkt, abs=4 * se + 0.08)


def test_bates_engine_matches_cos():
    params = (2.0, 0.04, 0.6, -0.7, 0.04)
    grid = time_grid(1.0, 52)
    p = simulate_bates(S0, R, Q, *params, grid, 200_000, lam=0.5, mu_j=-0.1, sigma_j=0.1, seed=4)
    F = S0 * math.exp((R - Q))
    ref = cos_price(cf_bates(*params, 0.5, -0.1, 0.1, 1.0), F, np.array([90.0, 100.0, 110.0]), 1.0, math.exp(-R))
    for K, c in zip((90.0, 100.0, 110.0), ref):
        v, se = mc(math.exp(-R) * np.maximum(p[:, -1] - K, 0))
        assert v == pytest.approx(c, abs=4 * se + 0.05)


def test_autocallable_cashflows_on_hand_paths():
    grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    paths = np.array([[100, 105, 90, 90, 90], [100, 90, 95, 99, 101], [100, 90, 80, 70, 65], [100, 90, 80, 70, 50],
                      [100, 90, 102, 90, 90]], dtype=float)
    v = autocallable(paths, grid, [0.25, 0.5, 0.75, 1.0], 0.02, 0.0)
    assert np.allclose(v, [1.02, 1.08, 1.0, 0.5, 1.04])
    assert np.allclose(expected_life(paths, grid, [0.25, 0.5, 0.75, 1.0]), [0.25, 1.0, 1.0, 1.0, 0.5])
    v2 = autocallable(paths, grid, [0.25, 0.5, 0.75, 1.0], 0.02, 0.0, memory=False)
    assert v2[1] == pytest.approx(1.02)


def test_brc_cpn_cliquet_on_hand_paths():
    grid = np.array([0.0, 0.5, 1.0])
    paths = np.array([[100, 55, 90], [100, 70, 90], [100, 120, 130], [100, 55, 110]], dtype=float)
    assert np.allclose(barrier_reverse_convertible(paths, grid, 0.08, 0.0), [0.98, 1.08, 1.08, 1.08])
    assert np.allclose(capital_protected_note(paths, grid, 0.8, 0.0), [1.0, 1.0, 1.24, 1.08])
    assert np.allclose(capital_protected_note(paths, grid, 0.8, 0.0, cap=0.2), [1.0, 1.0, 1.16, 1.08])
    c = cliquet(np.array([[100, 101, 110.0], [100, 90, 95.0]]), grid, [0.5, 1.0], 0.0, local_cap=0.02)
    assert c == pytest.approx([0.03, 0.0], abs=1e-12)


def test_solve_linear_parameter():
    assert solve_linear_parameter(lambda c: 0.9 + 2.0 * c, 1.0) == pytest.approx(0.05)
