import math

import numpy as np
from scipy.stats import norm

from edlab.vol.ssvi import SSVI


class SSVISurface:
    def __init__(self, ssvi, times, thetas, S0, r, q):
        self.ssvi = ssvi
        self.times = np.concatenate([[0.0], np.asarray(times, dtype=float)])
        self.thetas = np.concatenate([[0.0], np.asarray(thetas, dtype=float)])
        self.S0, self.r, self.q = S0, r, q

    def theta(self, t):
        t = np.asarray(t, dtype=float)
        last_slope = (self.thetas[-1] - self.thetas[-2]) / (self.times[-1] - self.times[-2])
        inside = np.interp(t, self.times, self.thetas)
        return np.where(t > self.times[-1], self.thetas[-1] + last_slope * (t - self.times[-1]), inside)

    def forward(self, t):
        return self.S0 * np.exp((self.r - self.q) * t)

    def total_variance(self, k, t):
        return self.ssvi.total_variance(k, np.maximum(self.theta(t), 1e-10))

    def implied_vol(self, K, t):
        k = np.log(K / self.forward(t))
        return np.sqrt(self.total_variance(k, t) / t)

    def local_vol(self, S, t, hk=1e-3, ht=1e-4):
        t = max(t, 2 * ht)
        k = np.log(np.asarray(S, dtype=float) / self.forward(t))
        w = self.total_variance(k, t)
        wp, wm = self.total_variance(k + hk, t), self.total_variance(k - hk, t)
        w1 = (wp - wm) / (2 * hk)
        w2 = (wp - 2 * w + wm) / hk ** 2
        wt = (self.total_variance(k, t + ht) - self.total_variance(k, t - ht)) / (2 * ht)
        denom = 1 - k * w1 / w + 0.25 * (-0.25 - 1 / w + k ** 2 / w ** 2) * w1 ** 2 + 0.5 * w2
        return np.sqrt(np.clip(wt / np.maximum(denom, 1e-8), 1e-6, 9.0))


def time_grid(T, steps_per_year=252, extra=()):
    n = max(int(round(T * steps_per_year)), 1)
    grid = set(np.round(np.linspace(0.0, T, n + 1), 10))
    grid.update(np.round(np.asarray(extra, dtype=float), 10))
    return np.array(sorted(g for g in grid if 0.0 <= g <= T + 1e-12))


def simulate_black(S0, r, q, vol, grid, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    dt = np.diff(grid)
    z = rng.standard_normal((n_paths // 2, len(dt)))
    z = np.vstack([z, -z])
    inc = (r - q - 0.5 * vol ** 2) * dt + vol * np.sqrt(dt) * z
    return S0 * np.exp(np.hstack([np.zeros((len(z), 1)), np.cumsum(inc, axis=1)]))


def simulate_local_vol(surface, grid, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    x = np.full(2 * half, math.log(surface.S0))
    out = np.empty((2 * half, len(grid)))
    out[:, 0] = surface.S0
    for i in range(1, len(grid)):
        t0, dt = grid[i - 1], grid[i] - grid[i - 1]
        sig = surface.local_vol(np.exp(x), t0 + 0.5 * dt)
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
        x = x + (surface.r - surface.q - 0.5 * sig ** 2) * dt + sig * math.sqrt(dt) * z
        out[:, i] = np.exp(x)
    return out


def simulate_bates(S0, r, q, kappa, theta, xi, rho, v0, grid, n_paths, lam=0.0, mu_j=0.0, sigma_j=0.0, seed=0, psi_c=1.5):
    rng = np.random.default_rng(seed)
    x = np.full(n_paths, math.log(S0))
    v = np.full(n_paths, float(v0))
    out = np.empty((n_paths, len(grid)))
    out[:, 0] = S0
    comp = lam * (math.exp(mu_j + 0.5 * sigma_j ** 2) - 1.0)
    for i in range(1, len(grid)):
        dt = grid[i] - grid[i - 1]
        e = math.exp(-kappa * dt)
        k0 = -rho * kappa * theta / xi * dt
        k1 = 0.5 * dt * (kappa * rho / xi - 0.5) - rho / xi
        k2 = 0.5 * dt * (kappa * rho / xi - 0.5) + rho / xi
        k3 = 0.5 * dt * (1 - rho ** 2)
        m = theta + (v - theta) * e
        s2 = v * xi ** 2 * e / kappa * (1 - e) + theta * xi ** 2 / (2 * kappa) * (1 - e) ** 2
        psi = s2 / m ** 2
        u = rng.random(n_paths)
        vn = np.empty(n_paths)
        lo = psi <= psi_c
        b2 = 2 / psi[lo] - 1 + np.sqrt(2 / psi[lo]) * np.sqrt(np.maximum(2 / psi[lo] - 1, 0.0))
        vn[lo] = m[lo] / (1 + b2) * (np.sqrt(b2) + norm.ppf(u[lo])) ** 2
        p = (psi[~lo] - 1) / (psi[~lo] + 1)
        beta = (1 - p) / m[~lo]
        uh = u[~lo]
        vn[~lo] = np.where(uh <= p, 0.0, np.log(np.maximum((1 - p) / np.maximum(1 - uh, 1e-300), 1e-300)) / beta)
        z = rng.standard_normal(n_paths)
        x = x + (r - q - comp) * dt + k0 + k1 * v + k2 * vn + np.sqrt(np.maximum(k3 * (v + vn), 0.0)) * z
        if lam > 0:
            nj = rng.poisson(lam * dt, n_paths)
            x = x + nj * mu_j + np.sqrt(nj) * sigma_j * rng.standard_normal(n_paths)
        v = vn
        out[:, i] = np.exp(x)
    return out
