import math

import numpy as np
from scipy.integrate import quad

from edlab.formulas.black import black_price


def vix_style_variance(strikes, call_mid, put_mid, F, T, rate):
    K = np.asarray(strikes, dtype=float)
    order = np.argsort(K)
    K, C, P = K[order], np.asarray(call_mid, float)[order], np.asarray(put_mid, float)[order]
    below = K[K <= F]
    K0 = below.max() if below.size else K.min()
    Q = np.where(K < K0, P, np.where(K > K0, C, 0.5 * (C + P)))
    dK = np.empty_like(K)
    dK[1:-1] = 0.5 * (K[2:] - K[:-2])
    dK[0], dK[-1] = K[1] - K[0], K[-1] - K[-2]
    var = 2.0 / T * math.exp(rate * T) * np.sum(dK / K ** 2 * Q) - (F / K0 - 1.0) ** 2 / T
    return float(var)


def fair_variance_from_smile(vol_of_k, F, T, k_min=-3.0, k_max=2.0):
    def integrand(k):
        K = F * math.exp(k)
        kind = "put" if K < F else "call"
        return float(black_price(F, K, T, vol_of_k(k), 1.0, kind)) / K
    left, _ = quad(integrand, k_min, 0.0, limit=500)
    right, _ = quad(integrand, 0.0, k_max, limit=500)
    return 2.0 / T * (left + right)


def realized_variance(closes, periods_per_year=252):
    r = np.diff(np.log(np.asarray(closes, dtype=float)))
    return float(periods_per_year * np.mean(r ** 2))


def vol_swap_convexity(mean_var, var_of_var):
    return math.sqrt(mean_var) - var_of_var / (8.0 * mean_var ** 1.5)


def variance_swap_pnl(strike_var, realized_var, vega_notional):
    return vega_notional / (2.0 * math.sqrt(strike_var)) * (realized_var - strike_var)
