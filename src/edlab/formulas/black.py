import numpy as np
from scipy.stats import norm

from ._common import as_arrays, option_sign, scalar_or_array


def black_d1_d2(F, K, T, vol):
    F, K, T, vol = as_arrays(F, K, T, vol)
    s = vol * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * s * s) / s
    return d1, d1 - s


def black_price(F, K, T, vol, df=1.0, kind="call"):
    w = option_sign(kind)
    F, K, T, vol, df = as_arrays(F, K, T, vol, df)
    s = vol * np.sqrt(T)
    intrinsic = df * np.maximum(w * (F - K), 0.0)
    d1, d2 = black_d1_d2(F, K, T, vol)
    with np.errstate(invalid="ignore"):
        price = df * w * (F * norm.cdf(w * d1) - K * norm.cdf(w * d2))
    return scalar_or_array(np.where(s > 0, price, intrinsic))


def bsm_forward(S, T, r, q=0.0):
    return S * np.exp((r - q) * T)


def bsm_price(S, K, T, r, vol, q=0.0, kind="call"):
    return black_price(bsm_forward(S, T, r, q), K, T, vol, np.exp(-r * T), kind)


def bsm_greeks(S, K, T, r, vol, q=0.0, kind="call"):
    w = option_sign(kind)
    S, K, T, r, vol, q = as_arrays(S, K, T, r, vol, q)
    sqrt_t = np.sqrt(T)
    s = vol * sqrt_t
    d1, d2 = black_d1_d2(bsm_forward(S, T, r, q), K, T, vol)
    eq, er = np.exp(-q * T), np.exp(-r * T)
    n1, n2 = norm.pdf(d1), norm.pdf(d2)
    Nw1, Nw2 = norm.cdf(w * d1), norm.cdf(w * d2)

    gamma = eq * n1 / (S * s)
    vega = S * eq * n1 * sqrt_t
    dd1_dT = (2.0 * (r - q) * T - d2 * s) / (2.0 * T * s)
    volga = vega * d1 * d2 / vol

    greeks = {
        "price": bsm_price(S, K, T, r, vol, q, kind),
        "delta": w * eq * Nw1,
        "gamma": gamma,
        "vega": vega,
        "theta": -S * eq * n1 * vol / (2.0 * sqrt_t) - w * r * K * er * Nw2 + w * q * S * eq * Nw1,
        "rho": w * K * T * er * Nw2,
        "epsilon": -w * S * T * eq * Nw1,
        "vanna": -eq * n1 * d2 / vol,
        "volga": volga,
        "charm": w * q * eq * Nw1 - eq * n1 * dd1_dT,
        "dual_delta": -w * er * Nw2,
        "dual_gamma": er * n2 / (K * s),
        "speed": -gamma / S * (1.0 + d1 / s),
        "zomma": gamma * (d1 * d2 - 1.0) / vol,
        "color": gamma * (q + 1.0 / (2.0 * T) + d1 * dd1_dT),
        "ultima": -vega / vol ** 2 * (d1 * d2 * (1.0 - d1 * d2) + d1 ** 2 + d2 ** 2),
    }
    return {k: scalar_or_array(v) for k, v in greeks.items()}
