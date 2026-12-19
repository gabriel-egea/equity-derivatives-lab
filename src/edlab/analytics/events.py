import math

import numpy as np
from scipy.optimize import nnls


def implied_event_move(T1, vol1, T2, vol2, base_vol=None):
    base = vol1 if base_vol is None else base_vol
    var_e = vol2 ** 2 * T2 - vol1 ** 2 * T1 - base ** 2 * (T2 - T1)
    sd = math.sqrt(max(var_e, 0.0))
    return {"event_variance": var_e, "event_sd": sd, "expected_abs_move": sd * math.sqrt(2 / math.pi)}


def fit_event_term_structure(T, vols, event_time):
    T, v = np.asarray(T, float), np.asarray(vols, float)
    A = np.column_stack([T, (T > event_time).astype(float)])
    x, _ = nnls(A, v ** 2 * T)
    resid = A @ x - v ** 2 * T
    return {"base_vol": float(math.sqrt(x[0])), "event_sd": float(math.sqrt(x[1])), "expected_abs_move": float(math.sqrt(x[1]) * math.sqrt(2 / math.pi)),
            "rmse_total_variance": float(np.sqrt(np.mean(resid ** 2)))}


def ex_event_vol(T, vols, event_time, event_sd):
    T, v = np.asarray(T, float), np.asarray(vols, float)
    w = v ** 2 * T - np.where(T > event_time, event_sd ** 2, 0.0)
    return np.sqrt(np.maximum(w, 0.0) / T)


def event_moves(dates, closes, event_dates, timing="after"):
    dates = np.asarray(dates)
    c = np.asarray(closes, float)
    out = []
    for e in event_dates:
        idx = int(np.searchsorted(dates, e))
        if idx >= len(dates):
            continue
        if timing == "after":
            if dates[idx] != e or idx + 1 >= len(dates):
                continue
            out.append(math.log(c[idx + 1] / c[idx]))
        else:
            if idx == 0:
                continue
            out.append(math.log(c[idx] / c[idx - 1]))
    return np.array(out)


def straddle_pnl_vs_move(implied_abs_move, realized_moves):
    m = np.abs(np.asarray(realized_moves, float))
    return {"mean_abs_move": float(m.mean()), "median_abs_move": float(np.median(m)), "share_exceeding_implied": float(np.mean(m > implied_abs_move)),
            "mean_pnl_long_straddle_in_moves": float(np.mean(m - implied_abs_move))}
