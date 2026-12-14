import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

TRADING_DAYS = 252


def _rolling_mean(x, window):
    x = np.asarray(x, dtype=float)
    out = np.full(x.size, np.nan)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out[window - 1:] = (c[window:] - c[:-window]) / window
    return out


def close_to_close(close, window):
    r = np.diff(np.log(close))
    var = _rolling_mean(r * r, window)
    return np.concatenate([[np.nan], np.sqrt(TRADING_DAYS * var)])


def parkinson_daily(high, low):
    return np.log(high / low) ** 2 / (4.0 * math.log(2.0))


def garman_klass_daily(open_, high, low, close):
    return 0.5 * np.log(high / low) ** 2 - (2.0 * math.log(2.0) - 1.0) * np.log(close / open_) ** 2


def rogers_satchell_daily(open_, high, low, close):
    return np.log(high / close) * np.log(high / open_) + np.log(low / close) * np.log(low / open_)


def rolling_vol(daily_variance, window):
    return np.sqrt(TRADING_DAYS * _rolling_mean(daily_variance, window))


def yang_zhang(open_, high, low, close, window):
    o = np.log(open_[1:] / close[:-1])
    c = np.log(close[1:] / open_[1:])
    rs = rogers_satchell_daily(open_[1:], high[1:], low[1:], close[1:])
    k = 0.34 / (1.34 + (window + 1) / (window - 1))

    def rolling_var(x):
        m = _rolling_mean(x, window)
        m2 = _rolling_mean(x * x, window)
        return (m2 - m * m) * window / (window - 1)

    var = rolling_var(o) + k * rolling_var(c) + (1 - k) * _rolling_mean(rs, window)
    return np.concatenate([[np.nan], np.sqrt(TRADING_DAYS * var)])


def ewma_variance(returns, lam=0.94, init=None):
    r = np.asarray(returns, dtype=float)
    v = np.empty(r.size)
    v[0] = r[:20].var() if init is None else init
    for t in range(1, r.size):
        v[t] = lam * v[t - 1] + (1 - lam) * r[t - 1] ** 2
    return v


@dataclass(frozen=True)
class Garch11:
    omega: float
    alpha: float
    beta: float

    @property
    def persistence(self):
        return self.alpha + self.beta

    @property
    def long_run_variance(self):
        return self.omega / (1.0 - self.persistence)

    def filter(self, returns):
        r = np.asarray(returns, dtype=float)
        h = np.empty(r.size)
        h[0] = r.var()
        for t in range(1, r.size):
            h[t] = self.omega + self.alpha * r[t - 1] ** 2 + self.beta * h[t - 1]
        return h

    def forecast_average_variance(self, h_next, horizon):
        p = self.persistence
        k = np.arange(horizon)
        return float(np.mean(self.long_run_variance + p ** k * (h_next - self.long_run_variance)))


def fit_garch11(returns):
    r = np.asarray(returns, dtype=float)
    r = r - r.mean()
    var = r.var()

    def nll(theta):
        omega, alpha, beta = theta
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.9999:
            return 1e10
        h = Garch11(omega, alpha, beta).filter(r)
        return 0.5 * np.sum(np.log(h) + r * r / h)

    best = min((minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-8, "maxiter": 5000})
                for x0 in ([var * 0.05, 0.05, 0.9], [var * 0.02, 0.1, 0.88], [var * 0.1, 0.08, 0.8])), key=lambda res: res.fun)
    return Garch11(*map(float, best.x))


@dataclass(frozen=True)
class HAR:
    intercept: float
    daily: float
    weekly: float
    monthly: float

    def predict(self, rv_d, rv_w, rv_m):
        return self.intercept + self.daily * rv_d + self.weekly * rv_w + self.monthly * rv_m


def har_features(rv):
    rv = np.asarray(rv, dtype=float)
    return rv, _rolling_mean(rv, 5), _rolling_mean(rv, 22)


def fit_har(rv, horizon=1):
    d, w, m = har_features(rv)
    target = np.full(rv.size, np.nan)
    future = _rolling_mean(rv, horizon)
    target[:-horizon] = future[horizon:]
    ok = np.isfinite(d) & np.isfinite(w) & np.isfinite(m) & np.isfinite(target)
    X = np.column_stack([np.ones(ok.sum()), d[ok], w[ok], m[ok]])
    coef, *_ = np.linalg.lstsq(X, target[ok], rcond=None)
    return HAR(*map(float, coef))


def forward_realized_variance(returns, horizon):
    r2 = np.asarray(returns, dtype=float) ** 2
    m = _rolling_mean(r2, horizon)
    out = np.full(r2.size, np.nan)
    out[:-horizon] = m[horizon:]
    return out


def mincer_zarnowitz(forecast, realized):
    ok = np.isfinite(forecast) & np.isfinite(realized)
    X = np.column_stack([np.ones(ok.sum()), forecast[ok]])
    coef, *_ = np.linalg.lstsq(X, realized[ok], rcond=None)
    pred = X @ coef
    ss_res = np.sum((realized[ok] - pred) ** 2)
    ss_tot = np.sum((realized[ok] - realized[ok].mean()) ** 2)
    return {"intercept": float(coef[0]), "slope": float(coef[1]), "r2": float(1 - ss_res / ss_tot),
            "rmse": float(np.sqrt(np.mean((forecast[ok] - realized[ok]) ** 2)))}
