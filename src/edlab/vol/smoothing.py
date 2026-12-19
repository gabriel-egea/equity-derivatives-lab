import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from edlab.vol.svi import SVI


def _linear_system(x):
    n = len(x)
    dx = np.diff(x)
    S = np.zeros((n - 1, n))
    idx = np.arange(n - 1)
    S[idx, idx] = -1.0 / dx
    S[idx, idx + 1] = 1.0 / dx
    B = S[1:] - S[:-1]
    return S, B


def arbitrage_free_calls(K, prices, F, df=1.0, weights=None, smoothness=0.0, lower=None):
    K = np.asarray(K, float)
    y = np.asarray(prices, float) / F
    x = K / F
    w = np.ones_like(y) if weights is None else np.asarray(weights, float)
    w = w / w.mean()
    S, B = _linear_system(x)
    A = np.vstack([S + 0.0, -S, B])
    b = np.concatenate([np.full(len(x) - 1, -df), np.zeros(len(x) - 1), np.zeros(len(x) - 2)])
    lo = np.maximum(df * (1.0 - x), 0.0)
    if lower is not None:
        lo = np.maximum(lo, np.asarray(lower, float) / F)
    hi = np.full_like(x, df)
    D = np.diff(np.eye(len(x)), 2, axis=0)
    H = np.diag(w) + smoothness * D.T @ D

    def obj(c):
        r = c - y
        return float(0.5 * r @ (w * r) + 0.5 * smoothness * np.sum((D @ c) ** 2))

    def grad(c):
        return w * (c - y) + smoothness * (D.T @ (D @ c))

    start = np.clip(y, lo, hi)
    res = minimize(obj, start, jac=grad, hess=lambda c: H, method="trust-constr",
                   constraints=[LinearConstraint(A, b, np.inf)], bounds=Bounds(lo, hi),
                   options={"maxiter": 3000, "gtol": 1e-12, "xtol": 1e-14})
    c = np.clip(res.x, lo, hi)
    return c * F, res


def arbitrage_violations(K, C, df=1.0, tol=1e-7):
    K, C = np.asarray(K, float), np.asarray(C, float)
    s = np.diff(C) / np.diff(K)
    return {"vertical": int(np.sum((s > tol) | (s < -df - tol))), "butterfly": int(np.sum(np.diff(s) < -tol))}


def fit_svi_arbitrage_free(k, total_variance, weights=None, k_check=(-1.5, 1.5), x0=None):
    from scipy.optimize import least_squares
    k = np.asarray(k, float)
    w = np.asarray(total_variance, float)
    sw = np.ones_like(k) if weights is None else np.sqrt(np.asarray(weights, float))
    kk = np.linspace(k_check[0], k_check[1], 301)

    def resid(p):
        s = SVI(*p)
        fit = (s.total_variance(k) - w) * sw
        g = s.durrleman_g(kk)
        pen_g = np.maximum(-g, 0.0) * 1e4 * sw.mean()
        lee = np.atleast_1d(max(p[1] * (1 + abs(p[2])) - 1.999, 0.0)) * 1e4 * sw.mean()
        pos = np.atleast_1d(max(-s.min_variance(), 0.0)) * 1e4 * sw.mean()
        return np.concatenate([fit, pen_g, lee, pos])

    lo, hi = (-1.0, 0.0, -0.999, -1.0, 0.005), (1.0, 2.0, 0.999, 1.0, 2.0)
    starts = [x0] if x0 is not None else []
    starts += [(float(np.clip(w.min(), -1, 1)), 0.1, r0, m0, s0) for r0 in (-0.9, -0.5, 0.0) for m0 in (-0.1, 0.0, 0.1) for s0 in (0.05, 0.2)]
    best = min((least_squares(resid, x, bounds=(lo, hi), x_scale="jac") for x in starts if x is not None), key=lambda r: r.cost)
    return SVI(*map(float, best.x))
