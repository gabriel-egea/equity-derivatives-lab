import math

import numpy as np
from scipy.signal import fftconvolve


def forward_variance_from_term(times, total_variances):
    t = np.concatenate([[0.0], np.asarray(times, float)])
    w = np.concatenate([[0.0], np.asarray(total_variances, float)])
    fv = np.diff(w) / np.diff(t)

    def xi0(u):
        u = np.asarray(u, float)
        idx = np.clip(np.searchsorted(t, u, side="right") - 1, 0, len(fv) - 1)
        return fv[idx]
    return xi0


def _hybrid_kernel(a, n_steps, dt):
    k = np.arange(2, n_steps + 1, dtype=float)
    b = ((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1.0 / a)
    return np.concatenate([[0.0, 0.0], (b * dt) ** a])


def volterra_hybrid(n_paths, n_steps, dt, H, rng):
    a = H - 0.5
    cov = np.array([[dt, dt ** (a + 1) / (a + 1)], [dt ** (a + 1) / (a + 1), dt ** (2 * a + 1) / (2 * a + 1)]])
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((n_paths, n_steps, 2))
    dW = z @ L.T
    G = _hybrid_kernel(a, n_steps, dt)
    X = dW[:, :, 0]
    conv = fftconvolve(X, G[None, :], axes=1)[:, :n_steps]
    Y = np.zeros((n_paths, n_steps + 1))
    Y[:, 1:] = math.sqrt(2 * a + 1) * (dW[:, :, 1] + conv)
    return Y, dW[:, :, 0]


def simulate_rbergomi(S0, xi0, H, eta, rho, T, n_steps, n_paths, seed=0, forward=None):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    Y, dW1 = volterra_hybrid(n_paths, n_steps, dt, H, rng)
    V = xi0(t)[None, :] * np.exp(eta * Y - 0.5 * eta ** 2 * t[None, :] ** (2 * H))
    dW2 = rng.standard_normal((n_paths, n_steps)) * math.sqrt(dt)
    dB = rho * dW1 + math.sqrt(1 - rho ** 2) * dW2
    inc = np.sqrt(V[:, :-1]) * dB - 0.5 * V[:, :-1] * dt
    logS = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)], axis=1)
    S = S0 * np.exp(logS)
    if forward is not None:
        S = S * (forward(t) / S0)[None, :]
    return t, S, V


def simulate_bergomi2f(S0, xi0, T, n_steps, n_paths, omega, theta, k1, k2, rho_xy, rho_sx, rho_sy, seed=0, forward=None):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    C = np.array([[1.0, rho_sx, rho_sy], [rho_sx, 1.0, rho_xy], [rho_sy, rho_xy, 1.0]])
    L = np.linalg.cholesky(C)
    alpha = 1.0 / math.sqrt((1 - theta) ** 2 + theta ** 2 + 2 * rho_xy * theta * (1 - theta))
    X = np.zeros(n_paths)
    Y = np.zeros(n_paths)
    logS = np.zeros(n_paths)
    S = np.empty((n_paths, n_steps + 1))
    S[:, 0] = S0
    ex1, ex2 = math.exp(-k1 * dt), math.exp(-k2 * dt)
    sd1, sd2 = math.sqrt((1 - ex1 ** 2) / (2 * k1)), math.sqrt((1 - ex2 ** 2) / (2 * k2))
    for i in range(n_steps):
        ti = t[i]
        vx = (1 - math.exp(-2 * k1 * ti)) / (2 * k1)
        vy = (1 - math.exp(-2 * k2 * ti)) / (2 * k2)
        cxy = (1 - math.exp(-(k1 + k2) * ti)) / (k1 + k2)
        var = alpha ** 2 * ((1 - theta) ** 2 * vx + theta ** 2 * vy + 2 * rho_xy * theta * (1 - theta) * cxy)
        xi = xi0(np.array([ti]))[0] * np.exp(omega * alpha * ((1 - theta) * X + theta * Y) - 0.5 * omega ** 2 * var)
        z = rng.standard_normal((n_paths, 3)) @ L.T
        logS += np.sqrt(xi * dt) * z[:, 0] - 0.5 * xi * dt
        X = ex1 * X + sd1 * z[:, 1]
        Y = ex2 * Y + sd2 * z[:, 2]
        S[:, i + 1] = S0 * np.exp(logS)
    if forward is not None:
        S = S * (forward(t) / S0)[None, :]
    return t, S


def bergomi_vol_of_vol(tau, omega, theta, k1, k2, rho_xy):
    alpha = 1.0 / math.sqrt((1 - theta) ** 2 + theta ** 2 + 2 * rho_xy * theta * (1 - theta))
    tau = np.asarray(tau, float)
    e1, e2 = np.exp(-k1 * tau), np.exp(-k2 * tau)
    return omega * alpha * np.sqrt((1 - theta) ** 2 * e1 ** 2 + theta ** 2 * e2 ** 2 + 2 * rho_xy * theta * (1 - theta) * e1 * e2)
