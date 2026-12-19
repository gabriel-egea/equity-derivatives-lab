import numpy as np


def reg_t_short_index_option(premium, underlying, strike, kind, multiplier=100.0, pct=0.15, min_pct=0.10):
    otm = max(strike - underlying, 0.0) if kind == "call" else max(underlying - strike, 0.0)
    base = premium + pct * underlying - otm
    floor = premium + min_pct * (underlying if kind == "call" else strike)
    return multiplier * max(base, floor)


def scenario_margin(value_fn, spot_moves, vol_moves=(0.0,), extreme_moves=(), extreme_weight=0.35):
    base = value_fn(0.0, 0.0)
    losses = []
    for s in spot_moves:
        for v in vol_moves:
            losses.append(base - value_fn(s, v))
    for s in extreme_moves:
        losses.append(extreme_weight * (base - value_fn(s, 0.0)))
    return float(max(max(losses), 0.0)), np.array(losses)


def portfolio_margin(value_fn, down=-0.08, up=0.06, n=10, vol_moves=(0.0,)):
    moves = np.linspace(down, up, n + 1)
    return scenario_margin(value_fn, moves, vol_moves)


def span_like(value_fn, scan_range, vol_range):
    moves = scan_range * np.array([0.0, 1 / 3, -1 / 3, 2 / 3, -2 / 3, 1.0, -1.0])
    m, losses = scenario_margin(value_fn, moves, (vol_range, -vol_range), extreme_moves=(3 * scan_range, -3 * scan_range))
    return m, losses
