import math

import numpy as np


def _idx(grid, times):
    return [int(np.argmin(np.abs(grid - t))) for t in times]


def down_and_out_put(paths, grid, strike, barrier, r):
    alive = paths.min(axis=1) > barrier
    return math.exp(-r * grid[-1]) * np.where(alive, np.maximum(strike - paths[:, -1], 0.0), 0.0)


def one_touch_down(paths, grid, barrier, r):
    return math.exp(-r * grid[-1]) * (paths.min(axis=1) <= barrier).astype(float)


def forward_start_call(paths, grid, t_start, r, moneyness=1.0):
    i = _idx(grid, [t_start])[0]
    return math.exp(-r * grid[-1]) * np.maximum(paths[:, -1] / paths[:, i] - moneyness, 0.0)


def cliquet(paths, grid, reset_times, r, local_cap=0.02, local_floor=-1.0, global_floor=0.0):
    idx = _idx(grid, [0.0] + list(reset_times))
    s = paths[:, idx]
    rets = np.clip(s[:, 1:] / s[:, :-1] - 1.0, local_floor, local_cap)
    return math.exp(-r * grid[-1]) * np.maximum(rets.sum(axis=1), global_floor)


def autocallable(paths, grid, obs_times, coupon, r, call_level=1.0, protection=0.6, funding=0.0, memory=True):
    idx = _idx(grid, obs_times)
    S0 = paths[:, 0]
    value = np.zeros(len(paths))
    alive = np.ones(len(paths), dtype=bool)
    for n, (i, t) in enumerate(zip(idx, obs_times), start=1):
        df = math.exp(-(r + funding) * t)
        perf = paths[:, i] / S0
        if n < len(idx):
            called = alive & (perf >= call_level)
            value[called] = df * (1.0 + coupon * (n if memory else 1))
            alive &= ~called
        else:
            hit = alive & (perf >= call_level)
            value[hit] = df * (1.0 + coupon * (n if memory else 1))
            rest = alive & ~hit
            value[rest] = df * np.where(perf[rest] >= protection, 1.0, perf[rest])
    return value


def expected_life(paths, grid, obs_times, call_level=1.0):
    idx = _idx(grid, obs_times)
    S0 = paths[:, 0]
    life = np.full(len(paths), obs_times[-1])
    alive = np.ones(len(paths), dtype=bool)
    for i, t in zip(idx[:-1], obs_times[:-1]):
        called = alive & (paths[:, i] / S0 >= call_level)
        life[called] = t
        alive &= ~called
    return life


def barrier_reverse_convertible(paths, grid, coupon, r, barrier=0.6, funding=0.0):
    T = grid[-1]
    perf = paths[:, -1] / paths[:, 0]
    knocked = paths.min(axis=1) / paths[:, 0] <= barrier
    redemption = np.where(knocked & (perf < 1.0), perf, 1.0)
    return math.exp(-(r + funding) * T) * (redemption + coupon)


def capital_protected_note(paths, grid, participation, r, funding=0.0, cap=None):
    T = grid[-1]
    perf = paths[:, -1] / paths[:, 0] - 1.0
    up = np.maximum(perf, 0.0)
    if cap is not None:
        up = np.minimum(up, cap)
    return math.exp(-(r + funding) * T) * (1.0 + participation * up)


def solve_linear_parameter(price_fn, target, lo=0.0, hi=1.0):
    a, b = price_fn(lo), price_fn(hi)
    return lo + (target - a) * (hi - lo) / (b - a)
