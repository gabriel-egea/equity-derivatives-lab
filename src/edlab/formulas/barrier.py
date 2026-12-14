import numpy as np
from scipy.stats import norm

from ._common import option_sign


def _terms(S, K, H, T, r, q, vol, phi, eta):
    st = vol * np.sqrt(T)
    mu = (r - q - 0.5 * vol * vol) / (vol * vol)
    lam = np.sqrt(mu * mu + 2.0 * r / (vol * vol))
    x1 = np.log(S / K) / st + (1 + mu) * st
    x2 = np.log(S / H) / st + (1 + mu) * st
    y1 = np.log(H * H / (S * K)) / st + (1 + mu) * st
    y2 = np.log(H / S) / st + (1 + mu) * st
    eq, er = np.exp(-q * T), np.exp(-r * T)
    A = phi * S * eq * norm.cdf(phi * x1) - phi * K * er * norm.cdf(phi * x1 - phi * st)
    B = phi * S * eq * norm.cdf(phi * x2) - phi * K * er * norm.cdf(phi * x2 - phi * st)
    C = phi * S * eq * (H / S) ** (2 * (mu + 1)) * norm.cdf(eta * y1) - phi * K * er * (H / S) ** (2 * mu) * norm.cdf(eta * y1 - eta * st)
    D = phi * S * eq * (H / S) ** (2 * (mu + 1)) * norm.cdf(eta * y2) - phi * K * er * (H / S) ** (2 * mu) * norm.cdf(eta * y2 - eta * st)
    return A, B, C, D


def barrier_price(S, K, H, T, r, vol, q=0.0, kind="call", barrier="down-and-out"):
    phi = option_sign(kind)
    direction, style = barrier.split("-and-")
    eta = 1.0 if direction == "down" else -1.0
    if (direction == "down" and S <= H) or (direction == "up" and S >= H):
        raise ValueError("spot already beyond the barrier")
    A, B, C, D = _terms(S, K, H, T, r, q, vol, phi, eta)
    if kind == "call" and direction == "down":
        knock_in = C if K >= H else A - B + D
    elif kind == "call" and direction == "up":
        knock_in = A if K >= H else B - C + D
    elif kind == "put" and direction == "down":
        knock_in = B - C + D if K >= H else A
    else:
        knock_in = A - B + D if K >= H else C
    if style == "in":
        return float(knock_in)
    vanilla = A
    return float(vanilla - knock_in)
