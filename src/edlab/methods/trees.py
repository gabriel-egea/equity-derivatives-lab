import math

import numpy as np

from edlab.formulas._common import option_sign
from edlab.formulas.black import bsm_price


def _peizer_pratt(z, n):
    return 0.5 + math.copysign(0.5, z) * math.sqrt(1.0 - math.exp(-((z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))) ** 2) * (n + 1.0 / 6.0)))


def lattice_parameters(S, K, T, r, vol, q, N, scheme):
    dt = T / N
    M = math.exp((r - q) * dt)
    if scheme == "crr":
        u = math.exp(vol * math.sqrt(dt))
        d = 1.0 / u
    elif scheme == "jr":
        drift = (r - q - 0.5 * vol * vol) * dt
        u = math.exp(drift + vol * math.sqrt(dt))
        d = math.exp(drift - vol * math.sqrt(dt))
    elif scheme == "tian":
        v = math.exp(vol * vol * dt)
        root = math.sqrt(v * v + 2.0 * v - 3.0)
        u = 0.5 * M * v * (v + 1.0 + root)
        d = 0.5 * M * v * (v + 1.0 - root)
    elif scheme == "lr":
        if N % 2 == 0:
            raise ValueError("Leisen-Reimer needs an odd number of steps")
        d1 = (math.log(S / K) + (r - q + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
        d2 = d1 - vol * math.sqrt(T)
        p = _peizer_pratt(d2, N)
        p_star = _peizer_pratt(d1, N)
        u = M * p_star / p
        d = (M - p * u) / (1.0 - p)
        return dt, u, d, p
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    p = (M - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("risk-neutral probability outside (0, 1); increase N")
    return dt, u, d, p


def binomial(S, K, T, r, vol, q=0.0, kind="call", american=False, N=500, scheme="crr", smoothing=False, greeks=False):
    w = option_sign(kind)
    dt, u, d, p = lattice_parameters(S, K, T, r, vol, q, N, scheme)
    disc = math.exp(-r * dt)
    j = np.arange(N + 1)
    if smoothing:
        spots = S * u ** j[:N] * d ** (N - 1 - j[:N])
        values = bsm_price(spots, K, dt, r, vol, q, kind)
        if american:
            values = np.maximum(values, w * (spots - K))
        last = N - 1
    else:
        spots = S * u ** j * d ** (N - j)
        values = np.maximum(w * (spots - K), 0.0)
        last = N
    keep = {}
    for i in range(last - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if american:
            nodes = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
            values = np.maximum(values, w * (nodes - K))
        if i <= 2:
            keep[i] = values.copy()
    price = float(values[0])
    if not greeks:
        return price
    s1 = S * np.array([d, u])
    s2 = S * np.array([d * d, u * d, u * u])
    v1, v2 = keep[1], keep[2]
    delta = (v1[1] - v1[0]) / (s1[1] - s1[0])
    gamma = ((v2[2] - v2[1]) / (s2[2] - s2[1]) - (v2[1] - v2[0]) / (s2[1] - s2[0])) / (0.5 * (s2[2] - s2[0]))
    theta = (v2[1] - price - delta * (s2[1] - S) - 0.5 * gamma * (s2[1] - S) ** 2) / (2.0 * dt)
    return {"price": price, "delta": float(delta), "gamma": float(gamma), "theta": float(theta)}


def binomial_richardson(S, K, T, r, vol, q=0.0, kind="call", american=False, N=500, scheme="crr", smoothing=True):
    n1 = N if scheme != "lr" else N | 1
    n2 = 2 * N if scheme != "lr" else (2 * N) | 1
    p1 = binomial(S, K, T, r, vol, q, kind, american, n1, scheme, smoothing)
    p2 = binomial(S, K, T, r, vol, q, kind, american, n2, scheme, smoothing)
    return (n2 * p2 - n1 * p1) / (n2 - n1)


def trinomial(S, K, T, r, vol, q=0.0, kind="call", american=False, N=500, stretch=math.sqrt(1.5)):
    w = option_sign(kind)
    dt = T / N
    dx = stretch * vol * math.sqrt(dt)
    nu = r - q - 0.5 * vol * vol
    pu = 0.5 / stretch ** 2 + 0.5 * nu * math.sqrt(dt) / (stretch * vol)
    pd = 0.5 / stretch ** 2 - 0.5 * nu * math.sqrt(dt) / (stretch * vol)
    pm = 1.0 - pu - pd
    if min(pu, pd, pm) <= 0.0:
        raise ValueError("negative trinomial probability; increase N")
    disc = math.exp(-r * dt)
    x = np.arange(-N, N + 1) * dx
    values = np.maximum(w * (S * np.exp(x) - K), 0.0)
    for i in range(N - 1, -1, -1):
        values = disc * (pu * values[2:] + pm * values[1:-1] + pd * values[:-2])
        if american:
            xi = np.arange(-i, i + 1) * dx
            values = np.maximum(values, w * (S * np.exp(xi) - K))
    return float(values[0])
