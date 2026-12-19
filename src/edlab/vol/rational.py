import math

import numpy as np
from scipy.special import erfcx

SQ2 = math.sqrt(2.0)
ISQ2PI = 1.0 / math.sqrt(2.0 * math.pi)


def normalized_call(x, s):
    if s <= 0:
        return max(math.exp(0.5 * x) - math.exp(-0.5 * x), 0.0)
    h, t = x / s, 0.5 * s
    if x <= 0:
        return 0.5 * math.exp(-0.5 * (h * h + t * t)) * (erfcx(-(h + t) / SQ2) - erfcx(-(h - t) / SQ2))
    return normalized_call(-x, s) + math.exp(0.5 * x) - math.exp(-0.5 * x)


def _derivs(x, s):
    h, t = x / s, 0.5 * s
    b1 = ISQ2PI * math.exp(-0.5 * (h * h + t * t))
    H2 = x * x / s ** 3 - s / 4
    H3 = H2 * H2 - 3 * x * x / s ** 4 - 0.25
    return b1, H2, H3


def implied_normalized(beta, x, max_iter=12):
    if x > 0:
        beta = beta - (math.exp(0.5 * x) - math.exp(-0.5 * x))
        x = -x
    upper = math.exp(0.5 * x)
    if not 0.0 < beta < upper:
        return float("nan"), 0
    if x == 0.0:
        from scipy.special import erfinv
        return 2 * SQ2 * float(erfinv(beta)), 1
    sc = math.sqrt(2.0 * abs(x))
    bc = normalized_call(x, sc)
    log_mode = beta < bc
    high_mode = (not log_mode) and (upper - beta) < 0.5 * (upper - bc)
    lo, hi = 0.0, math.inf
    if log_mode:
        s = _log_guess(beta, x, sc)
    else:
        s = _upper_guess(beta, x, sc, bc)
    for it in range(1, max_iter + 1):
        b = normalized_call(x, s)
        b1, H2, H3 = _derivs(x, s)
        gap = abs((upper - b) - (upper - beta)) / (upper - beta) if high_mode else abs(b - beta) / beta
        if gap <= 4e-16:
            return s, it
        if b > beta:
            hi = min(hi, s)
        else:
            lo = max(lo, s)
        if log_mode:
            if b <= 0:
                s = 0.5 * (lo + (hi if math.isfinite(hi) else 2 * s))
                continue
            R = b1 / b
            nu = (math.log(b) - math.log(beta)) / R
            h2 = H2 - R
            h3 = H3 - 3 * H2 * R + 2 * R * R
        elif high_mode:
            D = upper - b
            if D <= 0:
                s = 0.5 * (lo + s)
                continue
            Rp = b1 / D
            nu = (math.log(D) - math.log(upper - beta)) / (-Rp)
            h2 = H2 + Rp
            h3 = H3 + 3 * H2 * Rp + 2 * Rp * Rp
        else:
            nu = (b - beta) / b1
            h2, h3 = H2, H3
        step = nu * (1 - 0.5 * h2 * nu) / (1 - nu * (h2 - h3 * nu / 6))
        new = s - step
        if math.isfinite(new) and abs(step) <= 1e-14 * max(s, 1e-300):
            return new, it
        if not (lo < new < hi) or not math.isfinite(new):
            new = 0.5 * (lo + hi) if math.isfinite(hi) else 2 * s
        s = new
    return s, max_iter


def _log_guess(beta, x, sc):
    s = sc
    for _ in range(60):
        val = math.log(max(normalized_call(x, s), 1e-300))
        if val <= math.log(beta):
            break
        s *= 0.5
    lo, hi = s, 2 * s
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        if normalized_call(x, mid) > beta:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _upper_guess(beta, x, sc, bc):
    u = math.exp(0.5 * x)
    s = sc
    hi = sc
    while normalized_call(x, hi) < beta:
        hi *= 2
    lo = sc if hi == sc else hi / 2
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        if normalized_call(x, mid) > beta:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def implied_vol_rational(price, F, K, T, df=1.0, kind="call", return_iterations=False):
    x = math.log(F / K)
    beta = price / (df * math.sqrt(F * K))
    if kind == "put":
        x = -x
    s, it = implied_normalized(beta, x)
    v = s / math.sqrt(T)
    return (v, it) if return_iterations else v
