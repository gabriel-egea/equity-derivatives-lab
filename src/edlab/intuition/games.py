import math

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import norm


class GridPosterior:
    def __init__(self, grid, prior):
        self.grid = np.asarray(grid, dtype=float)
        p = np.asarray(prior, dtype=float)
        self.p = p / p.sum()

    def update(self, likelihood):
        post = self.p * likelihood
        self.p = post / post.sum()
        return self

    @property
    def mean(self):
        return float(np.sum(self.grid * self.p))

    @property
    def std(self):
        return float(math.sqrt(np.sum((self.grid - self.mean) ** 2 * self.p)))


def market_making_game(true_value, prior_mean, prior_std, signal_noise, half_width, n_rounds, seed=0, grid_points=2001):
    rng = np.random.default_rng(seed)
    grid = np.linspace(prior_mean - 8 * prior_std, prior_mean + 8 * prior_std, grid_points)
    post = GridPosterior(grid, norm.pdf(grid, prior_mean, prior_std))
    pnl = 0.0
    rows = []
    for t in range(n_rounds):
        mid = post.mean
        bid, ask = mid - half_width, mid + half_width
        signal = true_value + signal_noise * rng.standard_normal()
        if signal > ask:
            side = 1
            pnl += ask - true_value
            post.update(norm.sf((ask - grid) / signal_noise))
        elif signal < bid:
            side = -1
            pnl += true_value - bid
            post.update(norm.cdf((bid - grid) / signal_noise))
        else:
            side = 0
            post.update(norm.cdf((ask - grid) / signal_noise) - norm.cdf((bid - grid) / signal_noise))
        rows.append((t, mid, side, post.std, pnl))
    return np.array(rows)


def expected_max_normal(n):
    if n == 1:
        return 0.0
    x = np.linspace(-10, 10, 20001)
    return float(trapezoid(x * n * norm.pdf(x) * norm.cdf(x) ** (n - 1), x))


def winners_curse(n_bidders, signal_noise, value=100.0, shade=0.0, n_auctions=200000, seed=0):
    rng = np.random.default_rng(seed)
    signals = value + signal_noise * rng.standard_normal((n_auctions, n_bidders))
    bids = signals - shade
    win = bids.max(axis=1)
    return {"mean_winner_profit": float((value - win).mean()), "theory_overpayment": signal_noise * expected_max_normal(n_bidders) - shade}
