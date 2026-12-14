import math

import numpy as np
from scipy.stats import norm

from edlab.formulas.black import bsm_price


def heston_paths(S0, v0, kappa, theta, xi, rho, r, T, n_steps, n_paths, q=0.0, scheme="qe", seed=0, psi_c=1.5):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x = np.full(n_paths, math.log(S0))
    v = np.full(n_paths, float(v0))
    iv = np.zeros(n_paths)
    e = math.exp(-kappa * dt)
    k0 = -rho * kappa * theta / xi * dt
    k1 = 0.5 * dt * (kappa * rho / xi - 0.5) - rho / xi
    k2 = 0.5 * dt * (kappa * rho / xi - 0.5) + rho / xi
    k3 = 0.5 * dt * (1 - rho ** 2)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        if scheme == "full_truncation":
            vp = np.maximum(v, 0.0)
            z2 = rho * z1 + math.sqrt(1 - rho ** 2) * rng.standard_normal(n_paths)
            v_new = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
            x = x + (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
            iv += vp * dt
            v = v_new
            continue
        if scheme != "qe":
            raise ValueError(scheme)
        m = theta + (v - theta) * e
        s2 = v * xi ** 2 * e / kappa * (1 - e) + theta * xi ** 2 / (2 * kappa) * (1 - e) ** 2
        psi = s2 / m ** 2
        u = rng.random(n_paths)
        v_new = np.empty(n_paths)
        lo = psi <= psi_c
        b2 = 2 / psi[lo] - 1 + np.sqrt(2 / psi[lo]) * np.sqrt(np.maximum(2 / psi[lo] - 1, 0.0))
        a = m[lo] / (1 + b2)
        v_new[lo] = a * (np.sqrt(b2) + norm.ppf(u[lo])) ** 2
        hi = ~lo
        p = (psi[hi] - 1) / (psi[hi] + 1)
        beta = (1 - p) / m[hi]
        uh = u[hi]
        v_new[hi] = np.where(uh <= p, 0.0, np.log(np.maximum((1 - p) / np.maximum(1 - uh, 1e-300), 1e-300)) / beta)
        x = x + (r - q) * dt + k0 + k1 * v + k2 * v_new + np.sqrt(np.maximum(k3 * (v + v_new), 0.0)) * z1
        iv += 0.5 * (v + v_new) * dt
        v = v_new
    return np.exp(x), v, iv


def heston_conditional_call(S0, K, v0, kappa, theta, xi, rho, r, T, vT, iv, q=0.0):
    K = np.atleast_1d(K)
    s_eff = S0 * np.exp(rho / xi * (vT - v0 - kappa * theta * T + kappa * iv) - 0.5 * rho ** 2 * iv)
    vol_eff = np.sqrt(np.maximum((1 - rho ** 2) * iv / T, 1e-12))
    return np.array([bsm_price(s_eff, k, T, r, vol_eff, q) for k in K])


def _laguerre(x, degree):
    cols = [np.ones_like(x), 1 - x]
    if degree >= 2:
        cols.append(1 - 2 * x + 0.5 * x * x)
    if degree >= 3:
        cols.append(1 - 3 * x + 1.5 * x * x - x ** 3 / 6)
    return np.column_stack(cols[:degree + 1])


def gbm_paths_matrix(S0, r, q, vol, T, n_steps, n_paths, seed=0, antithetic=True):
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal((half, n_steps))
    if antithetic:
        z = np.vstack([z, -z])
    dt = T / n_steps
    inc = (r - q - 0.5 * vol ** 2) * dt + vol * math.sqrt(dt) * z
    return S0 * np.exp(np.hstack([np.zeros((len(z), 1)), np.cumsum(inc, axis=1)]))


def longstaff_schwartz_fit(paths, K, r, dt, kind="put", degree=3):
    sign = 1.0 if kind == "call" else -1.0
    n_paths, n_obs = paths.shape
    cash = np.maximum(sign * (paths[:, -1] - K), 0.0)
    coefs = [None] * n_obs
    for t in range(n_obs - 2, 0, -1):
        cash *= math.exp(-r * dt)
        S = paths[:, t]
        ex = np.maximum(sign * (S - K), 0.0)
        itm = ex > 0
        if itm.sum() > degree + 1:
            X = _laguerre(S[itm] / K, degree)
            beta, *_ = np.linalg.lstsq(X, cash[itm], rcond=None)
            coefs[t] = beta
            cont = X @ beta
            exercise = ex[itm] > cont
            idx = np.where(itm)[0][exercise]
            cash[idx] = ex[idx]
    price = math.exp(-r * dt) * cash.mean()
    return max(price, max(sign * (paths[0, 0] - K), 0.0)), coefs


def longstaff_schwartz_apply(paths, K, r, dt, coefs, kind="put", degree=3):
    sign = 1.0 if kind == "call" else -1.0
    n_paths, n_obs = paths.shape
    value = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    for t in range(1, n_obs):
        S = paths[:, t]
        ex = np.maximum(sign * (S - K), 0.0)
        if t == n_obs - 1:
            stop = alive & (ex > 0)
        elif coefs[t] is not None:
            cont = _laguerre(S / K, degree) @ coefs[t]
            stop = alive & (ex > 0) & (ex > cont)
        else:
            stop = np.zeros(n_paths, dtype=bool)
        value[stop] = math.exp(-r * dt * t) * ex[stop]
        alive &= ~stop
    return value


def andersen_broadie_upper(S0, K, r, q, vol, T, n_steps, coefs, n_outer=500, n_inner=200, kind="put", degree=3, seed=1):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    sign = 1.0 if kind == "call" else -1.0
    outer = gbm_paths_matrix(S0, r, q, vol, T, n_steps, n_outer, seed=seed, antithetic=False)

    def exercise_now(S, t):
        ex = np.maximum(sign * (S - K), 0.0)
        if t == n_steps:
            return ex > 0
        if coefs[t] is None:
            return np.zeros_like(S, dtype=bool)
        return (ex > 0) & (ex > _laguerre(S / K, degree) @ coefs[t])

    def continuation(S, t):
        sub = np.empty(len(S))
        for i, s in enumerate(S):
            inner = gbm_paths_matrix(s, r, q, vol, T - t * dt, n_steps - t, n_inner, seed=int(rng.integers(1 << 31)))
            vals = np.zeros(n_inner)
            alive = np.ones(n_inner, dtype=bool)
            for j in range(1, n_steps - t + 1):
                ex = np.maximum(sign * (inner[:, j] - K), 0.0)
                stop = alive & exercise_now(inner[:, j], t + j)
                vals[stop] = math.exp(-r * dt * j) * ex[stop]
                alive &= ~stop
            sub[i] = vals.mean()
        return sub

    M = np.zeros(n_outer)
    gap = np.maximum(sign * (outer[:, 0] - K), 0.0)
    exp_prev = continuation(outer[:, 0], 0)
    for t in range(1, n_steps + 1):
        S = outer[:, t]
        df = math.exp(-r * dt * t)
        ex = np.maximum(sign * (S - K), 0.0)
        stop = exercise_now(S, t)
        if t < n_steps:
            cont = continuation(S, t)
        else:
            cont = np.zeros(n_outer)
        L_t = np.where(stop, ex, cont) * df
        M = M + L_t - exp_prev
        gap = np.maximum(gap, ex * df - M)
        exp_prev = cont * df
    return float(gap.mean()), float(gap.std() / math.sqrt(n_outer))


def nearest_correlation(A, tol=1e-10, max_iter=1000):
    Y = np.array(A, dtype=float)
    dS = np.zeros_like(Y)
    for _ in range(max_iter):
        R = Y - dS
        w, V = np.linalg.eigh((R + R.T) / 2)
        X = (V * np.maximum(w, 0.0)) @ V.T
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        if np.linalg.norm(Y_new - Y, "fro") / max(np.linalg.norm(Y, "fro"), 1e-300) < tol:
            Y = Y_new
            break
        Y = Y_new
    return Y


def clip_and_rescale(A):
    w, V = np.linalg.eigh((np.asarray(A) + np.asarray(A).T) / 2)
    X = (V * np.maximum(w, 1e-12)) @ V.T
    d = np.sqrt(np.diag(X))
    return X / np.outer(d, d)


def importance_sampled_put(S, K, T, r, vol, q=0.0, n=100000, shift=None, seed=0):
    rng = np.random.default_rng(seed)
    if shift is None:
        shift = (math.log(K / S) - (r - q - 0.5 * vol ** 2) * T) / (vol * math.sqrt(T))
    z = rng.standard_normal(n) + shift
    ST = S * np.exp((r - q - 0.5 * vol ** 2) * T + vol * math.sqrt(T) * z)
    w = np.exp(-shift * z + 0.5 * shift ** 2)
    pay = math.exp(-r * T) * np.maximum(K - ST, 0.0) * w
    return float(pay.mean()), float(pay.std(ddof=1) / math.sqrt(n))


def stratified_normals(n, seed=0):
    rng = np.random.default_rng(seed)
    u = (np.arange(n) + rng.random(n)) / n
    return norm.ppf(u)


def moment_matched_normals(n, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    return (z - z.mean()) / z.std()
