from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm


@dataclass(frozen=True)
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def total_variance(self, k):
        k = np.asarray(k, dtype=float)
        return self.a + self.b * (self.rho * (k - self.m) + np.sqrt((k - self.m) ** 2 + self.sigma ** 2))

    def dw(self, k):
        k = np.asarray(k, dtype=float)
        return self.b * (self.rho + (k - self.m) / np.sqrt((k - self.m) ** 2 + self.sigma ** 2))

    def d2w(self, k):
        k = np.asarray(k, dtype=float)
        return self.b * self.sigma ** 2 / ((k - self.m) ** 2 + self.sigma ** 2) ** 1.5

    def implied_vol(self, k, T):
        return np.sqrt(np.maximum(self.total_variance(k), 0.0) / T)

    def durrleman_g(self, k):
        w, w1, w2 = self.total_variance(k), self.dw(k), self.d2w(k)
        return (1.0 - np.asarray(k) * w1 / (2.0 * w)) ** 2 - 0.25 * w1 ** 2 * (1.0 / w + 0.25) + 0.5 * w2

    def density(self, k):
        w = self.total_variance(k)
        d2 = -np.asarray(k) / np.sqrt(w) - 0.5 * np.sqrt(w)
        return self.durrleman_g(k) / np.sqrt(2.0 * np.pi * w) * np.exp(-0.5 * d2 ** 2)

    def min_variance(self):
        return self.a + self.b * self.sigma * np.sqrt(1.0 - self.rho ** 2)

    def wing_slopes(self):
        return self.b * (1.0 - self.rho), self.b * (1.0 + self.rho)


def fit_svi(k, total_variance, weights=None, bounds=((-1.0, 0.0, -0.999, -1.0, 0.005), (1.0, 2.0, 0.999, 1.0, 2.0))):
    k = np.asarray(k, dtype=float)
    w = np.asarray(total_variance, dtype=float)
    sw = np.ones_like(k) if weights is None else np.sqrt(np.asarray(weights, dtype=float))

    def residuals(p):
        return (SVI(*p).total_variance(k) - w) * sw

    lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
    starts = [(float(np.clip(w.min(), lo[0], hi[0])), 0.1, rho0, float(np.clip(m0, lo[3], hi[3])), s0)
              for rho0 in (-0.9, -0.5, 0.0, 0.5) for m0 in (k.min(), 0.0, 0.5 * (k.min() + k.max()), k.max())
              for s0 in (0.02, 0.1, 0.4)]
    best = min((least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14)
                for x0 in starts), key=lambda r: r.cost)
    return SVI(*map(float, best.x))


def black_call_from_svi(svi, F, K, T, df=1.0):
    k = np.log(np.asarray(K, dtype=float) / F)
    s = np.sqrt(svi.total_variance(k))
    d1 = -k / s + 0.5 * s
    return df * (F * norm.cdf(d1) - np.asarray(K) * norm.cdf(d1 - s))
