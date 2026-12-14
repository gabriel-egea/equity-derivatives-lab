import numpy as np
from scipy.optimize import minimize_scalar


def kelly_binary(p, win, loss=1.0):
    return p / loss - (1.0 - p) / win


def kelly_continuous(mu, sigma, rate=0.0):
    return (mu - rate) / sigma ** 2


def growth_rate(f, outcomes, probs=None):
    x = np.asarray(outcomes, dtype=float)
    w = np.full(len(x), 1.0 / len(x)) if probs is None else np.asarray(probs, dtype=float)
    base = 1.0 + f * x
    if np.any(base <= 0):
        return -np.inf
    return float(np.sum(w * np.log(base)))


def kelly_empirical(outcomes, probs=None, f_max=None):
    x = np.asarray(outcomes, dtype=float)
    hi = 1.0 / max(-x.min(), 1e-12) * 0.999999 if x.min() < 0 else 1e3
    lo = -1.0 / max(x.max(), 1e-12) * 0.999999 if x.max() > 0 else -1e3
    if f_max is not None:
        hi = min(hi, f_max)
    res = minimize_scalar(lambda f: -growth_rate(f, x, probs), bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    return float(res.x)


def simulate_wealth(f, outcomes, probs, n_bets, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(outcomes), size=(n_paths, n_bets), p=probs)
    r = np.asarray(outcomes, dtype=float)[idx]
    log_w = np.cumsum(np.log(np.maximum(1.0 + f * r, 1e-300)), axis=1)
    peak = np.maximum.accumulate(np.maximum(log_w, 0.0), axis=1)
    drawdown = 1.0 - np.exp(log_w - peak)
    return np.exp(log_w[:, -1]), drawdown.max(axis=1), np.exp(np.minimum(log_w.min(axis=1), 0.0))


def path_stats(returns, f):
    r = np.asarray(returns, dtype=float)
    w = np.cumprod(np.maximum(1.0 + f * r, 0.0))
    peak = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
    return {"terminal_wealth": float(w[-1]), "max_drawdown": float((1.0 - w / peak).max()), "ruined": bool(w.min() <= 0.0)}
