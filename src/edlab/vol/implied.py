import math

import numpy as np
from scipy.stats import norm

from edlab.formulas._common import option_sign

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _normalized_black(x, s, w):
    if s <= 0.0:
        return max(w * (math.exp(0.5 * x) - math.exp(-0.5 * x)), 0.0)
    d1 = x / s + 0.5 * s
    d2 = d1 - s
    return w * (math.exp(0.5 * x) * norm.cdf(w * d1) - math.exp(-0.5 * x) * norm.cdf(w * d2))


def _normalized_vega(x, s):
    return math.exp(-0.5 * (x / s) ** 2 - 0.125 * s * s) / _SQRT_2PI


def _solve_normalized(beta, x, w, tol, max_iter):
    intrinsic = max(w * (math.exp(0.5 * x) - math.exp(-0.5 * x)), 0.0)
    upper = math.exp(0.5 * x) if w > 0 else math.exp(-0.5 * x)
    if not (intrinsic < beta < upper):
        return float("nan"), 0
    if intrinsic > 0.0:
        beta = beta - intrinsic
        w = -w
    lo, hi = 0.0, 1.0
    while _normalized_black(x, hi, w) < beta:
        lo, hi = hi, 2.0 * hi
        if hi > 1e3:
            return float("nan"), 0
    s = min(max(math.sqrt(2.0 * abs(x)) if abs(x) > 1e-12 else beta * _SQRT_2PI, lo + 1e-12), hi)
    log_beta = math.log(beta)
    for it in range(1, max_iter + 1):
        b = _normalized_black(x, s, w)
        if b > 0.0:
            if b > beta:
                hi = min(hi, s)
            else:
                lo = max(lo, s)
            v = _normalized_vega(x, s)
            step = (math.log(b) - log_beta) * b / v if v > 0.0 else float("inf")
            candidate = s - step
        else:
            lo = max(lo, s)
            candidate = float("nan")
        if np.isfinite(candidate) and abs(candidate - s) <= tol * max(1.0, s):
            return candidate, it
        if not (lo < candidate < hi):
            candidate = 0.5 * (lo + hi)
            if hi - lo <= tol * max(1.0, hi):
                return candidate, it
        s = candidate
    return s, max_iter


def implied_vol_black(price, F, K, T, df=1.0, kind="call", tol=1e-14, max_iter=100, return_iterations=False):
    w = option_sign(kind)
    if T <= 0 or F <= 0 or K <= 0 or df <= 0 or not np.isfinite(price):
        return (float("nan"), 0) if return_iterations else float("nan")
    x = math.log(F / K)
    beta = price / (df * math.sqrt(F * K))
    s, it = _solve_normalized(beta, x, w, tol, max_iter)
    vol = s / math.sqrt(T)
    return (vol, it) if return_iterations else vol


def implied_vol_bsm(price, S, K, T, r, q=0.0, kind="call", **kw):
    return implied_vol_black(price, S * math.exp((r - q) * T), K, T, math.exp(-r * T), kind, **kw)


def implied_vol_bachelier(price, F, K, T, df=1.0, kind="call", tol=1e-12, max_iter=100):
    w = option_sign(kind)
    intrinsic = df * max(w * (F - K), 0.0)
    if T <= 0 or df <= 0 or not np.isfinite(price) or price <= intrinsic:
        return float("nan")
    target = price / df - (w * (F - K) if intrinsic > 0 else 0.0)
    m = -abs(F - K)
    sq = math.sqrt(T)

    def otm(sig):
        s = sig * sq
        d = m / s
        return m * norm.cdf(d) + s * norm.pdf(d)

    lo, hi = 0.0, max(target * _SQRT_2PI / sq, 1e-12)
    while otm(hi) < target:
        hi *= 2.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        s = mid * sq
        f = otm(mid) - target
        v = sq * norm.pdf(m / s)
        newton = mid - f / v if v > 0 else mid
        if f > 0:
            hi = mid
        else:
            lo = mid
        cand = newton if lo < newton < hi else 0.5 * (lo + hi)
        if abs(otm(cand) - target) <= tol * max(1.0, target):
            return cand
        if f > 0:
            hi = min(hi, mid)
        lo, hi = (cand, hi) if otm(cand) < target else (lo, cand)
    return 0.5 * (lo + hi)
