import math

import numpy as np


def minute_profile(timestamps_utc, closes, tz_offset_hours=-5):
    t = np.asarray(timestamps_utc)
    c = np.asarray(closes, float)
    days = np.array([str(x)[:10] for x in t])
    minute = np.array([(int(str(x)[11:13]) + tz_offset_hours) * 60 + int(str(x)[14:16]) for x in t])
    r = np.diff(np.log(c))
    same = days[1:] == days[:-1]
    r, m = r[same], minute[1:][same]
    bins = np.unique(m)
    var = np.array([np.mean(r[m == b] ** 2) for b in bins])
    return bins, var


def variance_clock_fraction(minute_var):
    v = np.asarray(minute_var, float)
    return np.concatenate([[0.0], np.cumsum(v)]) / v.sum()


def zero_dte_straddle_path(S, daily_vol, minute_var=None, n_minutes=390):
    sd_day = daily_vol / math.sqrt(252)
    if minute_var is None:
        remaining = 1 - np.linspace(0, 1, n_minutes + 1)
    else:
        remaining = 1 - variance_clock_fraction(minute_var)
    return S * sd_day * np.sqrt(np.maximum(remaining, 0.0)) * math.sqrt(2 / math.pi)


def implied_vs_realized_daily(implied_annual, next_day_returns):
    iv = np.asarray(implied_annual, float) / 100 / math.sqrt(252)
    rv = np.abs(np.asarray(next_day_returns, float))
    exp_abs = iv * math.sqrt(2 / math.pi)
    return {"mean_implied_abs_move": float(exp_abs.mean()), "mean_realized_abs_move": float(rv.mean()),
            "ratio_implied_to_realized": float(exp_abs.mean() / rv.mean()), "share_days_realized_above_implied": float(np.mean(rv > exp_abs)),
            "variance_ratio": float(np.mean(iv ** 2) / np.mean(np.asarray(next_day_returns, float) ** 2))}
