import math

import numpy as np

from edlab.formulas.black import bsm_price


def escrowed(S, K, T, r, vol, div_times, amounts, kind="call"):
    pv = sum(a * math.exp(-r * t) for t, a in zip(div_times, amounts) if 0 < t <= T)
    return float(bsm_price(S - pv, K, T, r, vol, 0.0, kind))


def strike_adjusted(S, K, T, r, vol, div_times, amounts, kind="call"):
    fv = sum(a * math.exp(r * (T - t)) for t, a in zip(div_times, amounts) if 0 < t <= T)
    return float(bsm_price(S, K + fv, T, r, vol, 0.0, kind))


def bos_vandermark(S, K, T, r, vol, div_times, amounts, kind="call"):
    near = sum(a * (T - t) / T * math.exp(-r * t) for t, a in zip(div_times, amounts) if 0 < t <= T)
    far = sum(a * t / T * math.exp(-r * t) for t, a in zip(div_times, amounts) if 0 < t <= T)
    return float(bsm_price(S - near, K + far * math.exp(r * T), T, r, vol, 0.0, kind))


def haug_haug_lewis(S, K, T, r, vol, td, D, kind="call"):
    if not 0 < td < T:
        return float(bsm_price(S, K, T, r, vol, 0.0, kind))
    from scipy.integrate import quad
    from scipy.stats import norm
    mu, sd = math.log(S) + (r - 0.5 * vol ** 2) * td, vol * math.sqrt(td)

    def integrand(z):
        s = math.exp(mu + sd * z)
        if s <= D:
            inner = 0.0 if kind == "call" else K * math.exp(-r * (T - td))
        else:
            inner = float(bsm_price(s - D, K, T - td, r, vol, 0.0, kind))
        return inner * norm.pdf(z)

    pts = [(math.log(D) - mu) / sd, (math.log(K + D) - mu) / sd]
    pts = sorted(p for p in pts if -12 < p < 12)
    val, _ = quad(integrand, -12, 12, points=pts or None, limit=400, epsabs=1e-12, epsrel=1e-12)
    return math.exp(-r * td) * val
