import math

import numpy as np
from scipy.stats import norm

MU1 = math.sqrt(2.0 / math.pi)


def realized_variance(r):
    r = np.asarray(r, dtype=float)
    return float(np.sum(r * r))


def bipower_variation(r):
    r = np.abs(np.asarray(r, dtype=float))
    return float(MU1 ** -2 * np.sum(r[1:] * r[:-1]))


def tripower_quarticity(r):
    a = np.abs(np.asarray(r, dtype=float)) ** (4.0 / 3.0)
    mu43 = 2 ** (2 / 3) * math.gamma(7 / 6) / math.gamma(0.5)
    n = len(r)
    return float(n * mu43 ** -3 * np.sum(a[2:] * a[1:-1] * a[:-2]))


def bns_jump_test(r):
    r = np.asarray(r, dtype=float)
    n = len(r)
    rv, bv, tq = realized_variance(r), bipower_variation(r), tripower_quarticity(r)
    theta = (math.pi / 2) ** 2 + math.pi - 5
    z = ((rv - bv) / rv) / math.sqrt(theta / n * max(1.0, tq / bv ** 2))
    return {"rv": rv, "bv": bv, "jump_share": max(0.0, (rv - bv) / rv), "z": z, "p_value": float(1 - norm.cdf(z))}


def intraday_profile(times_of_day, returns, n_bins=None):
    t = np.asarray(times_of_day)
    r = np.asarray(returns, dtype=float)
    keys = np.unique(t)
    prof = np.array([np.mean(r[t == k] ** 2) for k in keys])
    return keys, prof / prof.sum()


def variance_split_overnight(open_, high, low, close):
    o, c = np.asarray(open_, float), np.asarray(close, float)
    on = np.log(o[1:] / c[:-1])
    day = np.log(c[1:] / o[1:])
    total = on ** 2 + day ** 2
    return {"overnight_share": float(np.sum(on ** 2) / np.sum(total)), "overnight": on, "intraday": day}
