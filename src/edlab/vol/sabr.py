import math

import numpy as np
from scipy.optimize import least_squares


def hagan_lognormal(F, K, T, alpha, beta, rho, nu):
    F, K = float(F), np.asarray(K, dtype=float)
    fk = F * K
    logfk = np.log(F / K)
    one_b = 1.0 - beta
    fkb = fk ** (0.5 * one_b)
    z = nu / alpha * fkb * logfk
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log((np.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho))
        zx = np.where(np.abs(z) < 1e-7, 1.0 - 0.5 * rho * z, z / x)
    denom = fkb * (1 + one_b ** 2 / 24 * logfk ** 2 + one_b ** 4 / 1920 * logfk ** 4)
    corr = 1 + (one_b ** 2 / 24 * alpha ** 2 / fk ** one_b + 0.25 * rho * beta * nu * alpha / fkb + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
    return alpha / denom * zx * corr


def obloj(F, K, T, alpha, beta, rho, nu):
    F, K = float(F), np.asarray(K, dtype=float)
    logfk = np.log(F / K)
    one_b = 1.0 - beta
    if abs(one_b) < 1e-12:
        z = nu * logfk / alpha
    else:
        z = nu * (F ** one_b - K ** one_b) / (alpha * one_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log((np.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho))
        small = np.abs(z) < 1e-8
        safe_x = np.where(small, 1.0, x)
        lead = np.where(small, alpha * F ** (beta - 1) * (1 + 0.0 * logfk), nu * logfk / safe_x)
        lead = np.where(np.abs(logfk) < 1e-12, alpha * F ** (beta - 1), lead)
    fk = F * K
    corr = 1 + (one_b ** 2 / 24 * alpha ** 2 / fk ** one_b + 0.25 * rho * beta * nu * alpha / fk ** (0.5 * one_b) + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
    return lead * corr


def fit_sabr(F, K, T, vols, beta=1.0, weights=None, formula=obloj):
    K, vols = np.asarray(K, float), np.asarray(vols, float)
    w = np.ones_like(K) if weights is None else np.sqrt(np.asarray(weights, float))
    atm = float(np.interp(F, K, vols))

    def resid(p):
        a, rho, nu = p
        v = formula(F, K, T, a, beta, rho, nu)
        return np.where(np.isfinite(v), v - vols, 1.0) * w

    best = None
    for rho0 in (-0.7, -0.3, 0.0):
        for nu0 in (0.5, 1.5, 3.0):
            x0 = [atm * F ** (1 - beta), rho0, nu0]
            r = least_squares(resid, x0, bounds=([1e-4, -0.999, 1e-3], [10.0 * max(1.0, F ** (1 - beta)), 0.999, 20.0]))
            if best is None or r.cost < best.cost:
                best = r
    a, rho, nu = best.x
    return {"alpha": float(a), "beta": beta, "rho": float(rho), "nu": float(nu)}


def sabr_density(F, K_grid, T, params, df=1.0, formula=obloj):
    from edlab.formulas.black import black_price
    K = np.asarray(K_grid, float)
    v = formula(F, K, T, params["alpha"], params["beta"], params["rho"], params["nu"])
    C = black_price(F, K, T, v, df, "call")
    dens = np.gradient(np.gradient(C, K), K) / df
    return dens


def normal_sabr_vol(F, K, T, alpha, rho, nu):
    K = np.asarray(K, float)
    z = nu / alpha * (F - K)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log((np.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho))
        zx = np.where(np.abs(z) < 1e-8, 1.0 - 0.5 * rho * z, z / x)
    return alpha * zx * (1 + (2 - 3 * rho ** 2) / 24 * nu ** 2 * T)


def fit_normal_sabr(F, K, T, normal_vols, weights=None):
    K, v = np.asarray(K, float), np.asarray(normal_vols, float)
    w = np.ones_like(K) if weights is None else np.sqrt(np.asarray(weights, float))
    atm = float(np.interp(F, K, v))

    def resid(p):
        return (normal_sabr_vol(F, K, T, *p) - v) * w

    best = None
    for rho0 in (-0.7, -0.3, 0.0):
        for nu0 in (0.3, 1.0, 3.0):
            r = least_squares(resid, [atm, rho0, nu0], bounds=([1e-6, -0.999, 1e-4], [10 * atm, 0.999, 50.0]))
            if best is None or r.cost < best.cost:
                best = r
    return {"alpha": float(best.x[0]), "rho": float(best.x[1]), "nu": float(best.x[2])}


def simulate_sabr(F0, T, alpha, beta, rho, nu, n_steps, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    half = n_paths // 2
    F = np.full(2 * half, float(F0))
    a = np.full(2 * half, float(alpha))
    alive = np.ones(2 * half, bool)
    for _ in range(n_steps):
        z1 = rng.standard_normal(half)
        z2 = rng.standard_normal(half)
        z1, z2 = np.concatenate([z1, -z1]), np.concatenate([z2, -z2])
        w2 = rho * z1 + math.sqrt(1 - rho * rho) * z2
        a_new = a * np.exp(nu * math.sqrt(dt) * w2 - 0.5 * nu * nu * dt)
        if beta == 1.0:
            F = F * np.exp(a * math.sqrt(dt) * z1 - 0.5 * a ** 2 * dt)
        else:
            F = np.where(alive, F + a * np.maximum(F, 0.0) ** beta * math.sqrt(dt) * z1, 0.0)
            alive &= F > 0
            F = np.maximum(F, 0.0)
        a = a_new
    return F


def sabr_backbone(F_grid, alpha, beta):
    F_grid = np.asarray(F_grid, float)
    return alpha * F_grid ** (beta - 1.0)


def bartlett_delta(F, K, T, params, formula=obloj, h=1e-4, df=1.0, kind="call"):
    from edlab.formulas.black import black_price
    a, b, r, n = params["alpha"], params["beta"], params["rho"], params["nu"]
    dF = h * F

    def price(f, alpha):
        return black_price(f, K, T, formula(f, K, T, alpha, b, r, n), df, kind)

    sticky_alpha = (price(F + dF, a) - price(F - dF, a)) / (2 * dF)
    da = a * h
    dvda = (price(F, a + da) - price(F, a - da)) / (2 * da)
    return sticky_alpha + dvda * r * n / F ** b
