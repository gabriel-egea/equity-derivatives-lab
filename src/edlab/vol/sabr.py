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
