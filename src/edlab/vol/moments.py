import math

import numpy as np
from scipy.optimize import brentq

from edlab.formulas.black import black_price


def bkm_moments(strikes, call_prices, put_prices, forward, T, discount=1.0):
    K = np.asarray(strikes, dtype=float)
    C, P = np.asarray(call_prices, float), np.asarray(put_prices, float)
    order = np.argsort(K)
    K, C, P = K[order], C[order], P[order]
    S = forward * discount
    r = -math.log(discount) / T
    Q = np.where(K > S, C, P)
    dK = np.gradient(K)
    lk = np.log(K / S)
    V = np.sum(2 * (1 - lk) / K ** 2 * Q * dK)
    W = np.sum((6 * lk - 3 * lk ** 2) / K ** 2 * Q * dK)
    X = np.sum((12 * lk ** 2 - 4 * lk ** 3) / K ** 2 * Q * dK)
    erT = math.exp(r * T)
    mu = erT - 1 - erT * V / 2 - erT * W / 6 - erT * X / 24
    var = erT * V - mu ** 2
    skew = (erT * W - 3 * mu * erT * V + 2 * mu ** 3) / var ** 1.5
    kurt = (erT * X - 4 * mu * erT * W + 6 * erT * mu ** 2 * V - 3 * mu ** 4) / var ** 2
    return {"mean": mu, "variance": var, "vol": math.sqrt(var / T), "skewness": skew, "kurtosis": kurt}


def cboe_skew_index(skewness):
    return 100.0 - 10.0 * skewness


def strike_for_forward_delta(vol_of_k, F, T, delta, kind="call"):
    from scipy.stats import norm

    def f(k):
        v = max(float(vol_of_k(k)), 1e-4)
        d1 = (-k + 0.5 * v * v * T) / (v * np.sqrt(T))
        return (norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1.0) - delta
    w = 6.0 * float(vol_of_k(0.0)) * math.sqrt(T)
    grid = np.linspace(0.0, w if kind == "call" else -w, 601)
    vals = np.array([f(k) for k in grid])
    idx = np.where(np.sign(vals[1:]) != np.sign(vals[:-1]))[0]
    if len(idx) == 0:
        raise ValueError("delta not bracketed")
    i = idx[0]
    a, b = sorted((grid[i], grid[i + 1]))
    return F * math.exp(brentq(f, a, b))


def delta_skew_metrics(vol_of_k, F, T, deltas=(0.25, 0.10)):
    out = {"atm": float(vol_of_k(0.0))}
    for d in deltas:
        kc = math.log(strike_for_forward_delta(vol_of_k, F, T, d, "call") / F)
        kp = math.log(strike_for_forward_delta(vol_of_k, F, T, -d, "put") / F)
        vc, vp = float(vol_of_k(kc)), float(vol_of_k(kp))
        tag = int(round(100 * d))
        out[f"rr{tag}"] = vc - vp
        out[f"bf{tag}"] = 0.5 * (vc + vp) - out["atm"]
        out[f"k_call{tag}"], out[f"k_put{tag}"] = kc, kp
    return out
