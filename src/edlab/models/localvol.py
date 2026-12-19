import math

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares

from edlab.formulas.black import black_price
from edlab.vol.rational import implied_vol_rational


class SliceSurface:
    def __init__(self, S0, times, slices, forwards, discounts):
        self.S0 = float(S0)
        self.times = np.asarray(times, float)
        self.slices = list(slices)
        self.fwd = np.asarray(forwards, float)
        self.df = np.asarray(discounts, float)

    def forward(self, t):
        t = np.asarray(t, float)
        lf = np.log(np.concatenate([[self.S0], self.fwd]))
        tt = np.concatenate([[0.0], self.times])
        slope = (lf[-1] - lf[-2]) / (tt[-1] - tt[-2])
        return np.exp(np.where(t > tt[-1], lf[-1] + slope * (t - tt[-1]), np.interp(t, tt, lf)))

    def discount(self, t):
        t = np.asarray(t, float)
        ld = np.log(np.concatenate([[1.0], self.df]))
        tt = np.concatenate([[0.0], self.times])
        slope = (ld[-1] - ld[-2]) / (tt[-1] - tt[-2])
        return np.exp(np.where(t > tt[-1], ld[-1] + slope * (t - tt[-1]), np.interp(t, tt, ld)))

    def _bracket(self, t):
        T = self.times
        if t <= T[0]:
            return None, 0, t / T[0], 1.0 / T[0]
        if t >= T[-1]:
            return len(T) - 1, None, t / T[-1], 1.0 / T[-1]
        j = int(np.searchsorted(T, t))
        a = (t - T[j - 1]) / (T[j] - T[j - 1])
        return j - 1, j, a, 1.0 / (T[j] - T[j - 1])

    def w_and_derivs(self, k, t):
        k = np.asarray(k, float)
        i, j, a, da = self._bracket(t)
        if i is None:
            s = self.slices[j]
            return a * s.total_variance(k), a * s.dw(k), a * s.d2w(k), da * s.total_variance(k)
        if j is None:
            s = self.slices[i]
            return a * s.total_variance(k), a * s.dw(k), a * s.d2w(k), da * s.total_variance(k)
        s0, s1 = self.slices[i], self.slices[j]
        w = (1 - a) * s0.total_variance(k) + a * s1.total_variance(k)
        w1 = (1 - a) * s0.dw(k) + a * s1.dw(k)
        w2 = (1 - a) * s0.d2w(k) + a * s1.d2w(k)
        wt = (s1.total_variance(k) - s0.total_variance(k)) * da
        return w, w1, w2, wt

    def total_variance(self, k, t):
        return self.w_and_derivs(k, t)[0]

    def implied_vol(self, K, t):
        k = np.log(np.asarray(K, float) / self.forward(t))
        return np.sqrt(self.total_variance(k, t) / t)

    def local_vol(self, S, t, floor=1e-4, cap=4.0):
        t = max(float(t), 1e-6)
        k = np.log(np.asarray(S, float) / self.forward(t))
        w, w1, w2, wt = self.w_and_derivs(k, t)
        den = 1 - k * w1 / w + 0.25 * (-0.25 - 1 / w + k ** 2 / w ** 2) * w1 ** 2 + 0.5 * w2
        return np.sqrt(np.clip(np.maximum(wt, 0.0) / np.maximum(den, 1e-8), floor ** 2, cap ** 2))


def simulate_local_vol_curve(surface, grid, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    x = np.full(2 * half, math.log(surface.S0))
    out = np.empty((2 * half, len(grid)))
    out[:, 0] = surface.S0
    lf = np.log(surface.forward(grid))
    for i in range(1, len(grid)):
        t0, dt = grid[i - 1], grid[i] - grid[i - 1]
        sig = surface.local_vol(np.exp(x), t0 + 0.5 * dt)
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
        x = x + (lf[i] - lf[i - 1]) - 0.5 * sig ** 2 * dt + sig * math.sqrt(dt) * z
        out[:, i] = np.exp(x)
    return out


def _grid(x_max=4.0, n=401, center=1.0, intensity=0.15):
    u = np.linspace(0.0, 1.0, n)
    c1, c2 = np.arcsinh(-center / intensity), np.arcsinh((x_max - center) / intensity)
    x = center + intensity * np.sinh(c1 + u * (c2 - c1))
    x[0] = 0.0
    return x


def _implicit_step(x, c, var_dt):
    n = len(x)
    h = np.diff(x)
    hm, hp = h[:-1], h[1:]
    a = np.broadcast_to(var_dt, x.shape)[1:-1] * 0.5 * x[1:-1] ** 2
    lo = -a * 2 / (hm * (hm + hp))
    up = -a * 2 / (hp * (hm + hp))
    di = 1 + a * 2 / (hm * hp)
    ab = np.zeros((3, n))
    ab[1, 0] = ab[1, -1] = 1.0
    ab[1, 1:-1] = di
    ab[0, 2:] = up
    ab[2, :-2] = lo
    rhs = c.copy()
    rhs[0], rhs[-1] = 1.0, 0.0
    return solve_banded((1, 1), ab, rhs)


class AndreasenHuge:
    def __init__(self, x_grid=None):
        self.x = _grid() if x_grid is None else np.asarray(x_grid, float)
        self.times, self.nodes, self.log_sig, self.prices = [], [], [], [np.maximum(1.0 - self.x, 0.0)]

    def sigma(self, idx, x):
        return np.exp(np.interp(np.log(np.maximum(x, 1e-8)), np.log(self.nodes[idx]), self.log_sig[idx]))

    def _propagate(self, c_prev, dt, nodes, log_sig):
        sig = np.exp(np.interp(np.log(np.maximum(self.x, 1e-8)), np.log(nodes), log_sig))
        return _implicit_step(self.x, c_prev, sig ** 2 * dt)

    def add_expiry(self, T, x_quotes, vols, nodes=None, weights=None):
        x_quotes, vols = np.asarray(x_quotes, float), np.asarray(vols, float)
        t_prev = self.times[-1] if self.times else 0.0
        dt = T - t_prev
        if nodes is None:
            nodes = np.quantile(x_quotes, np.linspace(0, 1, 8))
        nodes = np.unique(nodes)
        target = black_price(1.0, x_quotes, T, vols)
        d1 = -np.log(x_quotes) / (vols * math.sqrt(T)) + 0.5 * vols * math.sqrt(T)
        vega = np.maximum(math.sqrt(T) * np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi), 1e-6)
        w = np.ones_like(vols) if weights is None else np.sqrt(np.asarray(weights, float))
        c_prev = self.prices[-1]

        def resid(p):
            c = self._propagate(c_prev, dt, nodes, p)
            return (np.interp(x_quotes, self.x, c) - target) / vega * w

        x0 = np.log(np.interp(nodes, x_quotes, vols))
        r = least_squares(resid, x0, bounds=(np.log(0.01), np.log(3.0)), x_scale=1.0)
        self.times.append(T)
        self.nodes.append(nodes)
        self.log_sig.append(r.x)
        self.prices.append(self._propagate(c_prev, dt, nodes, r.x))
        return r

    def call(self, x, T):
        idx = int(np.searchsorted(self.times, T - 1e-12))
        if idx >= len(self.times):
            raise ValueError("beyond last expiry")
        t_prev = self.times[idx - 1] if idx > 0 else 0.0
        c = _implicit_step(self.x, self.prices[idx], self.sigma(idx, self.x) ** 2 * (T - t_prev))
        return np.interp(np.asarray(x, float), self.x, c)

    def implied_vol(self, x, T):
        c = self.call(x, T)
        return np.array([implied_vol_rational(max(ci, 1e-14), 1.0, xi, T) for ci, xi in zip(c, np.atleast_1d(x))])
