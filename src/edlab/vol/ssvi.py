from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SSVI:
    rho: float
    eta: float
    gamma: float

    def phi(self, theta):
        theta = np.asarray(theta, dtype=float)
        return self.eta / (theta ** self.gamma * (1.0 + theta) ** (1.0 - self.gamma))

    def total_variance(self, k, theta):
        k = np.asarray(k, dtype=float)
        p = self.phi(theta)
        return 0.5 * theta * (1.0 + self.rho * p * k + np.sqrt((p * k + self.rho) ** 2 + 1.0 - self.rho ** 2))

    def implied_vol(self, k, theta, T):
        return np.sqrt(self.total_variance(k, theta) / T)

    def butterfly_conditions(self, theta):
        theta = np.asarray(theta, dtype=float)
        p = self.phi(theta)
        a = theta * p * (1.0 + abs(self.rho))
        b = theta * p ** 2 * (1.0 + abs(self.rho))
        return a, b

    def is_butterfly_free(self, theta):
        a, b = self.butterfly_conditions(theta)
        return bool(np.all(a < 4.0) and np.all(b <= 4.0 + 1e-12))

    def is_calendar_free(self, thetas):
        th = np.asarray(thetas, dtype=float)
        if np.any(np.diff(th) < 0):
            return False
        grid = np.linspace(th.min(), th.max(), 200)
        d = np.gradient(grid * self.phi(grid), grid)
        return bool(np.all(d >= -1e-10) and 0.0 <= self.gamma <= 1.0)


def fit_ssvi(slices_k, slices_w, slices_weights, thetas, x0=(-0.7, 1.0, 0.4)):
    def resid(p):
        s = SSVI(*p)
        out = []
        for k, w, wt, th in zip(slices_k, slices_w, slices_weights, thetas):
            out.append((s.total_variance(k, th) - w) * np.sqrt(wt))
        a, b = s.butterfly_conditions(np.asarray(thetas))
        pen = np.concatenate([np.maximum(a - 3.999, 0.0), np.maximum(b - 4.0, 0.0)]) * 1e3
        return np.concatenate(out + [pen])
    res = least_squares(resid, x0, bounds=([-0.999, 1e-4, 0.0], [0.999, 10.0, 0.5]))
    return SSVI(*map(float, res.x))
