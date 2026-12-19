import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from edlab.vol.ssvi import SSVI


@dataclass(frozen=True)
class ESSVI:
    rho0: float
    rho1: float
    eta: float
    gamma: float
    theta_min: float
    theta_max: float

    def rho(self, theta):
        u = np.clip((np.asarray(theta, float) - self.theta_min) / (self.theta_max - self.theta_min), 0.0, 1.0)
        return self.rho0 + (self.rho1 - self.rho0) * u

    def total_variance(self, k, theta):
        r = self.rho(theta)
        return SSVI(float(r), self.eta, self.gamma).total_variance(k, theta)


def fit_essvi(slices_k, slices_w, slices_weights, thetas, x0=(-0.8, -0.6, 1.0, 0.4)):
    th = np.asarray(thetas, float)

    def model(p):
        return ESSVI(p[0], p[1], p[2], p[3], float(th.min()), float(th.max()))

    def resid(p):
        m = model(p)
        out = []
        for k, w, wt, t in zip(slices_k, slices_w, slices_weights, th):
            out.append((m.total_variance(k, t) - w) * np.sqrt(wt))
        kk = np.linspace(-1.5, 1.5, 61)
        pen = []
        for t1, t2 in zip(th[:-1], th[1:]):
            pen.append(np.maximum(m.total_variance(kk, t1) - m.total_variance(kk, t2), 0.0) * 1e3)
        for t in th:
            r = float(m.rho(t))
            phi = SSVI(r, m.eta, m.gamma).phi(t)
            pen.append(np.atleast_1d(np.maximum(t * phi * (1 + abs(r)) - 3.999, 0.0) * 1e3))
            pen.append(np.atleast_1d(np.maximum(t * phi ** 2 * (1 + abs(r)) - 4.0, 0.0) * 1e3))
        return np.concatenate(out + pen)

    r = least_squares(resid, x0, bounds=([-0.999, -0.999, 1e-4, 0.0], [0.999, 0.999, 10.0, 0.5]))
    return model(r.x)


def durrleman_g(w_fn, k, h=1e-4):
    k = np.asarray(k, float)
    w = w_fn(k)
    w1 = (w_fn(k + h) - w_fn(k - h)) / (2 * h)
    w2 = (w_fn(k + h) - 2 * w + w_fn(k - h)) / h ** 2
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def interpolate_total_variance(k, t, times, w_slices):
    times = np.asarray(times, float)
    W = np.asarray(w_slices, float)
    if t <= times[0]:
        return W[0] * t / times[0]
    if t >= times[-1]:
        return W[-1] * t / times[-1]
    j = int(np.searchsorted(times, t))
    a = (t - times[j - 1]) / (times[j] - times[j - 1])
    return (1 - a) * W[j - 1] + a * W[j]


def lee_max_moment_from_slope(beta):
    beta = np.asarray(beta, float)
    with np.errstate(divide="ignore"):
        return (2 - beta) ** 2 / (8 * beta)


def lee_slope_from_moment(p):
    p = np.asarray(p, float)
    return 2 - 4 * (np.sqrt(p * p + p) - p)
