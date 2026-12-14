import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, qmc


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float

    @property
    def ci95(self):
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


def summarize(samples):
    samples = np.asarray(samples, dtype=float)
    return MCResult(float(samples.mean()), float(samples.std(ddof=1) / math.sqrt(samples.size)))


def normals(n_paths, n_steps, rng=None, antithetic=False, sobol=False, bridge=False, seed=0):
    if sobol:
        u = qmc.Sobol(d=n_steps, scramble=True, seed=seed).random(n_paths)
        z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        return brownian_bridge_increments(z) if bridge else z
    rng = np.random.default_rng(seed) if rng is None else rng
    if antithetic:
        half = rng.standard_normal((n_paths // 2, n_steps))
        return np.vstack([half, -half])
    return rng.standard_normal((n_paths, n_steps))


def brownian_bridge_increments(z):
    n_paths, n = z.shape
    W = np.zeros((n_paths, n + 1))
    W[:, n] = math.sqrt(n) * z[:, 0]
    filled = [0, n]
    col = 1
    queue = [(0, n)]
    while queue and col < n:
        nxt = []
        for left, right in queue:
            if right - left < 2:
                continue
            mid = (left + right) // 2
            a, b = (right - mid) / (right - left), (mid - left) / (right - left)
            std = math.sqrt((mid - left) * (right - mid) / (right - left))
            W[:, mid] = a * W[:, left] + b * W[:, right] + std * z[:, col]
            col += 1
            nxt += [(left, mid), (mid, right)]
        queue = nxt
    return np.diff(W, axis=1)


def gbm_paths(S, r, q, vol, T, z, scheme="exact"):
    n_paths, n_steps = z.shape
    dt = T / n_steps
    dW = math.sqrt(dt) * z
    if scheme == "exact":
        log_inc = (r - q - 0.5 * vol * vol) * dt + vol * dW
        return S * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_inc, axis=1)], axis=1))
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = S
    for i in range(n_steps):
        s = paths[:, i]
        if scheme == "euler":
            paths[:, i + 1] = s * (1.0 + (r - q) * dt + vol * dW[:, i])
        elif scheme == "milstein":
            paths[:, i + 1] = s * (1.0 + (r - q) * dt + vol * dW[:, i] + 0.5 * vol * vol * (dW[:, i] ** 2 - dt))
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
    return paths


def control_variate(y, controls, control_means):
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.asarray(c, dtype=float) for c in controls])
    Xc = X - X.mean(axis=0)
    beta, *_ = np.linalg.lstsq(Xc, y - y.mean(), rcond=None)
    adjusted = y - (X - np.asarray(control_means, dtype=float)) @ beta
    return summarize(adjusted), beta


def european_mc(S, K, T, r, vol, q=0.0, kind="call", n_paths=200_000, seed=0, antithetic=False, sobol=False, control=False):
    z = normals(n_paths, 1, antithetic=antithetic, sobol=sobol, seed=seed)
    ST = gbm_paths(S, r, q, vol, T, z)[:, -1]
    w = 1.0 if kind == "call" else -1.0
    disc = math.exp(-r * T)
    payoff = disc * np.maximum(w * (ST - K), 0.0)
    if control:
        return control_variate(payoff, [disc * ST], [S * math.exp(-q * T)])[0]
    if antithetic and not sobol:
        half = n_paths // 2
        return summarize(0.5 * (payoff[:half] + payoff[half:]))
    return summarize(payoff)


def delta_pathwise(S, K, T, r, vol, q=0.0, n_paths=200_000, seed=0):
    ST = gbm_paths(S, r, q, vol, T, normals(n_paths, 1, seed=seed))[:, -1]
    return summarize(math.exp(-r * T) * (ST > K) * ST / S)


def delta_likelihood_ratio(S, K, T, r, vol, q=0.0, n_paths=200_000, seed=0, payoff="call"):
    z = normals(n_paths, 1, seed=seed)[:, 0]
    ST = S * np.exp((r - q - 0.5 * vol * vol) * T + vol * math.sqrt(T) * z)
    pay = np.maximum(ST - K, 0.0) if payoff == "call" else (ST > K).astype(float)
    return summarize(math.exp(-r * T) * pay * z / (S * vol * math.sqrt(T)))


def barrier_mc(S, K, H, T, r, vol, q=0.0, kind="call", barrier="up-and-out", n_paths=200_000, n_steps=50, seed=0,
               correction="none"):
    z = normals(n_paths, n_steps, seed=seed, antithetic=True)
    paths = gbm_paths(S, r, q, vol, T, z)
    w = 1.0 if kind == "call" else -1.0
    direction, style = barrier.split("-and-")
    up = direction == "up"
    dt = T / n_steps
    level = H
    if correction == "bgk":
        level = H * math.exp((-0.5826 if up else 0.5826) * vol * math.sqrt(dt))
    if correction == "bridge":
        x = np.log(paths / H)
        a, b = x[:, :-1], x[:, 1:]
        cross_inside = np.exp(-2.0 * a * b / (vol * vol * dt))
        beyond = (a >= 0) | (b >= 0) if up else (a <= 0) | (b <= 0)
        p_step = np.where(beyond, 1.0, cross_inside)
        survive = np.prod(1.0 - p_step, axis=1)
    else:
        hit = (paths.max(axis=1) >= level) if up else (paths.min(axis=1) <= level)
        survive = (~hit).astype(float)
    alive = survive if style == "out" else 1.0 - survive
    payoff = math.exp(-r * T) * np.maximum(w * (paths[:, -1] - K), 0.0) * alive
    half = n_paths // 2
    return summarize(0.5 * (payoff[:half] + payoff[half:]))
