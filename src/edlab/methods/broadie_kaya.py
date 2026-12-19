import math

import numpy as np
from scipy.special import ive


def integrated_variance_cf(a, vu, vt, dt, kappa, theta, xi):
    a = np.asarray(a, float)
    if a.ndim == 1:
        a = a[None, :]
    nu = 2 * kappa * theta / xi ** 2 - 1
    g = np.sqrt(kappa ** 2 - 2 * xi ** 2 * 1j * a)
    eg, ek = np.exp(-g * dt), math.exp(-kappa * dt)
    vu, vt = np.asarray(vu, float)[:, None], np.asarray(vt, float)[:, None]
    sq = np.sqrt(vu * vt)
    z1 = sq * 4 * g * np.exp(-0.5 * g * dt) / (xi ** 2 * (1 - eg))
    z2 = sq * 4 * kappa * math.exp(-0.5 * kappa * dt) / (xi ** 2 * (1 - ek))
    ang = np.unwrap(np.angle(z1), axis=1)
    wind = np.round((ang - np.angle(z1)) / (2 * np.pi))
    ratio = ive(nu, z1) / ive(nu, z2) * np.exp(np.abs(z1.real) - z2) * np.exp(2j * np.pi * nu * wind)
    pre = g * np.exp(-0.5 * (g - kappa) * dt) * (1 - ek) / (kappa * (1 - eg))
    ex = np.exp((vu + vt) / xi ** 2 * (kappa * (1 + ek) / (1 - ek) - g * (1 + eg) / (1 - eg)))
    return pre * ex * ratio


def conditional_mean_integrated_variance(vu, vt, dt, kappa, theta, xi, h=1e-4):
    phi = integrated_variance_cf(np.array([h]), vu, vt, dt, kappa, theta, xi)[:, 0]
    return np.maximum(np.angle(phi) / h, 1e-10)


def sample_integrated_variance(vu, vt, dt, kappa, theta, xi, rng, n_terms=500, width=30.0, iters=40):
    m = conditional_mean_integrated_variance(vu, vt, dt, kappa, theta, xi)
    u_eps = width * m + 1e-8
    h = 2 * np.pi / u_eps
    j = np.arange(1, n_terms + 1)
    grid = h[:, None] * j[None, :]
    out = np.empty(len(vu))
    U = rng.random(len(vu))
    chunk = 2000
    for s in range(0, len(vu), chunk):
        e = slice(s, s + chunk)
        n = len(U[e])
        phis = integrated_variance_cf(grid[e], vu[e], vt[e], dt, kappa, theta, xi)
        re = phis.real / j[None, :]
        hh = h[e][:, None]

        def cdf(x):
            return (hh[:, 0] * x) / np.pi + 2 / np.pi * np.sum(np.sin(hh * j[None, :] * x[:, None]) * re, axis=1)

        lo, hi = np.zeros(n), u_eps[e].copy()
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            below = cdf(mid) < U[e]
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        out[e] = 0.5 * (lo + hi)
    return out


def broadie_kaya_terminal(S0, T, r, q, kappa, theta, xi, rho, v0, n_paths, seed=0, **kw):
    rng = np.random.default_rng(seed)
    d = 4 * kappa * theta / xi ** 2
    c = xi ** 2 * (1 - math.exp(-kappa * T)) / (4 * kappa)
    lam = v0 * math.exp(-kappa * T) / c
    vT = c * rng.noncentral_chisquare(d, lam, n_paths)
    I = sample_integrated_variance(np.full(n_paths, v0), vT, T, kappa, theta, xi, rng, **kw)
    m = math.log(S0) + (r - q) * T - 0.5 * I + rho / xi * (vT - v0 - kappa * theta * T + kappa * I)
    z = rng.standard_normal(n_paths)
    return np.exp(m + np.sqrt(np.maximum((1 - rho ** 2) * I, 0.0)) * z), vT, I


def heston_euler_terminal(S0, T, r, q, kappa, theta, xi, rho, v0, n_steps, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x = np.full(n_paths, math.log(S0))
    v = np.full(n_paths, float(v0))
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + math.sqrt(1 - rho ** 2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        x += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
    return np.exp(x)
