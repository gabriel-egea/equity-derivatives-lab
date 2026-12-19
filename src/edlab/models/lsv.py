import math

import numpy as np


def conditional_mean(x, y, centers, bandwidth):
    d = (centers[:, None] - x[None, :]) / bandwidth
    w = np.exp(-0.5 * d * d)
    return (w @ y) / np.maximum(w.sum(axis=1), 1e-300)


def simulate_lsv(surface, kappa, theta, xi, rho, v0, grid, n_paths, seed=0, n_bins=60, bandwidth_scale=1.5, return_leverage=False):
    rng = np.random.default_rng(seed)
    x = np.full(n_paths, math.log(surface.S0))
    v = np.full(n_paths, float(v0))
    out = np.empty((n_paths, len(grid)))
    out[:, 0] = surface.S0
    lf = np.log(surface.forward(grid))
    lev = []
    for i in range(1, len(grid)):
        t0, dt = grid[i - 1], grid[i] - grid[i - 1]
        if i == 1:
            L = surface.local_vol(np.exp(x), max(t0, 1e-4)) / math.sqrt(v0)
        else:
            sd = float(np.std(x))
            h = bandwidth_scale * sd * n_paths ** (-0.2)
            centers = np.linspace(np.quantile(x, 0.001), np.quantile(x, 0.999), n_bins)
            ev = conditional_mean(x[:: max(1, n_paths // 20000)], v[:: max(1, n_paths // 20000)], centers, h)
            ev_p = np.interp(x, centers, ev)
            L = surface.local_vol(np.exp(x), t0) / np.sqrt(np.maximum(ev_p, 1e-8))
            if return_leverage:
                lev.append((t0, centers, surface.local_vol(np.exp(centers), t0) / np.sqrt(np.maximum(ev, 1e-8))))
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + math.sqrt(1 - rho * rho) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        sig = L * np.sqrt(vp)
        x = x + (lf[i] - lf[i - 1]) - 0.5 * sig ** 2 * dt + sig * math.sqrt(dt) * z1
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
        out[:, i] = np.exp(x)
    return (out, lev) if return_leverage else out


def forward_start_vols(paths, grid, T1, T2, strikes_rel):
    from edlab.vol.rational import implied_vol_rational
    i1, i2 = int(np.argmin(np.abs(grid - T1))), int(np.argmin(np.abs(grid - T2)))
    R = paths[:, i2] / paths[:, i1]
    R = R / R.mean()
    tau = grid[i2] - grid[i1]
    out = []
    for k in strikes_rel:
        if k < 1:
            out.append(implied_vol_rational(np.mean(np.maximum(k - R, 0.0)), 1.0, k, tau, kind="put"))
        else:
            out.append(implied_vol_rational(np.mean(np.maximum(R - k, 0.0)), 1.0, k, tau))
    return np.array(out)
