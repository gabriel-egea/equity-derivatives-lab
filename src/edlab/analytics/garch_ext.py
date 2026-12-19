import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class GJR:
    omega: float
    alpha: float
    gamma: float
    beta: float

    def variances(self, r):
        r = np.asarray(r, dtype=float)
        h = np.empty(len(r) + 1)
        h[0] = np.var(r)
        for t, x in enumerate(r):
            h[t + 1] = self.omega + (self.alpha + self.gamma * (x < 0)) * x * x + self.beta * h[t]
        return h

    @property
    def persistence(self):
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def long_run_variance(self):
        return self.omega / (1.0 - self.persistence)

    def news_impact(self, shocks, h=None):
        h = self.long_run_variance if h is None else h
        s = np.asarray(shocks, dtype=float)
        return self.omega + (self.alpha + self.gamma * (s < 0)) * s * s + self.beta * h

    def forecast(self, h_next, horizon):
        lr, p = self.long_run_variance, self.persistence
        k = np.arange(horizon)
        return lr + (h_next - lr) * p ** k


@dataclass(frozen=True)
class EGARCH:
    omega: float
    alpha: float
    gamma: float
    beta: float

    def variances(self, r):
        r = np.asarray(r, dtype=float)
        lh = np.empty(len(r) + 1)
        lh[0] = math.log(np.var(r))
        c = math.sqrt(2.0 / math.pi)
        for t, x in enumerate(r):
            z = x / math.exp(0.5 * lh[t])
            lh[t + 1] = self.omega + self.alpha * (abs(z) - c) + self.gamma * z + self.beta * lh[t]
        return np.exp(lh)

    def forecast(self, h_next, horizon):
        lh = np.empty(horizon)
        lh[0] = math.log(h_next)
        for k in range(1, horizon):
            lh[k] = self.omega + self.beta * lh[k - 1]
        return np.exp(lh)

    def news_impact(self, shocks, h):
        z = np.asarray(shocks, dtype=float) / math.sqrt(h)
        return np.exp(self.omega + self.alpha * (np.abs(z) - math.sqrt(2 / math.pi)) + self.gamma * z + self.beta * math.log(h))


def _nll(h, r):
    h = h[:-1]
    if np.any(h <= 0) or not np.all(np.isfinite(h)):
        return 1e12
    return 0.5 * np.sum(np.log(2 * math.pi * h) + r * r / h)


def fit_gjr(returns):
    r = np.asarray(returns, dtype=float)
    v = np.var(r)

    def obj(p):
        w, a, g, b = p
        if w <= 0 or a < 0 or b < 0 or a + g < 0 or a + 0.5 * g + b >= 0.9999:
            return 1e12
        return _nll(GJR(w, a, g, b).variances(r), r)

    best = None
    for x0 in ([v * 0.02, 0.03, 0.1, 0.88], [v * 0.05, 0.08, 0.05, 0.85]):
        res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-10, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    return GJR(*best.x), -best.fun


def fit_egarch(returns):
    r = np.asarray(returns, dtype=float)
    lv = math.log(np.var(r))

    def obj(p):
        w, a, g, b = p
        if abs(b) >= 0.9999:
            return 1e12
        return _nll(EGARCH(w, a, g, b).variances(r), r)

    res = minimize(obj, [lv * 0.02, 0.12, -0.08, 0.98], method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-10, "fatol": 1e-8})
    return EGARCH(*res.x), -res.fun


def simulate_gjr(model, n, seed=0):
    rng = np.random.default_rng(seed)
    h = model.long_run_variance
    out = np.empty(n)
    for t in range(n):
        out[t] = math.sqrt(h) * rng.standard_normal()
        h = model.omega + (model.alpha + model.gamma * (out[t] < 0)) * out[t] ** 2 + model.beta * h
    return out


def simulate_egarch(model, n, seed=0):
    rng = np.random.default_rng(seed)
    lh = model.omega / (1 - model.beta)
    out = np.empty(n)
    c = math.sqrt(2 / math.pi)
    for t in range(n):
        z = rng.standard_normal()
        out[t] = math.exp(0.5 * lh) * z
        lh = model.omega + model.alpha * (abs(z) - c) + model.gamma * z + model.beta * lh
    return out
