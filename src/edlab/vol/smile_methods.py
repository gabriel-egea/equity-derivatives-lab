import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from edlab.formulas.black import black_price


def _vega(F, K, T, vol, df=1.0):
    d1 = (math.log(F / K) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))
    return df * F * norm.pdf(d1) * math.sqrt(T)


def _vanna(F, K, T, vol, df=1.0):
    d1 = (math.log(F / K) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    return -df * norm.pdf(d1) * d2 / vol


def _volga(F, K, T, vol, df=1.0):
    d1 = (math.log(F / K) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    return _vega(F, K, T, vol, df) * d1 * d2 / vol


def vanna_volga(F, T, pillars, K, df=1.0):
    (K1, v1), (K2, v2), (K3, v3) = pillars
    s = v2
    A = np.array([[f(F, Ki, T, s, df) for Ki in (K1, K2, K3)] for f in (_vega, _vanna, _volga)])
    out = []
    for k in np.atleast_1d(K):
        b = np.array([_vega(F, k, T, s, df), _vanna(F, k, T, s, df), _volga(F, k, T, s, df)])
        x = np.linalg.solve(A, b)
        corr = sum(xi * (float(black_price(F, Ki, T, vi, df)) - float(black_price(F, Ki, T, s, df))) for xi, Ki, vi in zip(x, (K1, K2, K3), (v1, v2, v3)))
        price = float(black_price(F, k, T, s, df)) + corr
        try:
            out.append(brentq(lambda v: float(black_price(F, k, T, v, df)) - price, 1e-4, 5.0))
        except ValueError:
            out.append(float("nan"))
    return np.array(out)


def forward_delta(F, K, T, vol):
    d1 = (np.log(F / np.asarray(K, float)) + 0.5 * np.asarray(vol, float) ** 2 * T) / (np.asarray(vol, float) * math.sqrt(T))
    return norm.cdf(d1)


def fit_delta_polynomial(F, K, T, vols, degree=4, weights=None):
    d = forward_delta(F, K, T, vols)
    w = None if weights is None else np.sqrt(np.asarray(weights, float))
    coef = np.polyfit(d - 0.5, vols, degree, w=w)
    return coef


def delta_polynomial_vol(F, K, T, coef):
    out = []
    for k in np.atleast_1d(K):
        f = lambda v: v - max(float(np.polyval(coef, forward_delta(F, k, T, v) - 0.5)), 1e-4)
        try:
            out.append(brentq(f, 1e-4, 5.0, xtol=1e-14))
        except ValueError:
            out.append(float("nan"))
    return np.array(out)
