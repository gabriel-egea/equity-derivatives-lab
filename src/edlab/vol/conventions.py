import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from edlab.formulas.black import bsm_price
from edlab.methods.american import alo_call, alo_put


def log_moneyness(K, F):
    return np.log(np.asarray(K, dtype=float) / F)


def standardized_moneyness(K, F, vol, T):
    return log_moneyness(K, F) / (vol * math.sqrt(T))


def _d1(F, K, T, vol):
    return (math.log(F / K) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))


def delta(S, K, T, r, q, vol, kind="call", convention="spot"):
    F = S * math.exp((r - q) * T)
    d1 = _d1(F, K, T, vol)
    d2 = d1 - vol * math.sqrt(T)
    w = 1.0 if kind == "call" else -1.0
    if convention == "forward":
        return w * norm.cdf(w * d1)
    if convention == "spot":
        return w * math.exp(-q * T) * norm.cdf(w * d1)
    if convention == "forward-pa":
        return w * (K / F) * norm.cdf(w * d2)
    if convention == "spot-pa":
        return w * math.exp(-q * T) * (K / F) * norm.cdf(w * d2)
    raise ValueError(convention)


def strike_from_delta(target, S, T, r, q, vol_of_strike, kind="call", convention="spot"):
    F = S * math.exp((r - q) * T)
    f = lambda k: delta(S, F * math.exp(k), T, r, q, float(vol_of_strike(F * math.exp(k))), kind, convention) - target
    v0 = float(vol_of_strike(F))
    w = 8 * v0 * math.sqrt(T)
    grid = np.linspace(-w, w, 801)
    vals = np.array([f(k) for k in grid])
    ok = np.isfinite(vals[1:]) & np.isfinite(vals[:-1])
    idx = np.where(ok & (vals[:-1] > 0) & (vals[1:] <= 0))[0]
    if len(idx) == 0:
        raise ValueError("delta not attainable")
    i = idx[-1] if kind == "call" else idx[0]
    return F * math.exp(brentq(f, grid[i], grid[i + 1], xtol=1e-14))


def atm_strike(S, T, r, q, vol_of_strike, definition="forward"):
    F = S * math.exp((r - q) * T)
    if definition == "spot":
        return S
    if definition == "forward":
        return F
    sign = 1.0 if definition == "dns" else -1.0 if definition == "dns-pa" else None
    if sign is None:
        raise ValueError(definition)
    K = F
    for _ in range(100):
        v = float(vol_of_strike(K))
        new = F * math.exp(sign * 0.5 * v * v * T)
        if abs(new - K) < 1e-12 * F:
            return new
        K = new
    return K


def american_implied_vol(price, S, K, T, r, q=0.0, kind="put", lo=0.05, hi=2.5):
    fn = alo_put if kind == "put" else alo_call
    intrinsic = max(K - S, 0.0) if kind == "put" else max(S - K, 0.0)
    if price <= intrinsic + 1e-12:
        return float("nan")
    return brentq(lambda v: fn(S, K, T, r, v, q)[0] - price, lo, hi, xtol=1e-12)


def de_americanize(price, S, K, T, r, q=0.0, kind="put"):
    vol = american_implied_vol(price, S, K, T, r, q, kind)
    return vol, float(bsm_price(S, K, T, r, vol, q, kind))
