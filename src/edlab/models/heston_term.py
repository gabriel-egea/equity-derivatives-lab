import numpy as np
from scipy.optimize import least_squares


def heston_expected_variance(T, kappa, theta, v0):
    T = np.asarray(T, float)
    x = kappa * T
    f = np.where(x < 1e-8, 1.0 - 0.5 * x, -np.expm1(-x) / np.where(x < 1e-8, 1.0, x))
    return theta + (v0 - theta) * f


def fit_heston_term(T, variances, bounds=((0.05, 1e-4, 1e-4), (30.0, 2.0, 4.0)), x0=None):
    T, v = np.asarray(T, float), np.asarray(variances, float)

    def resid(p):
        return (heston_expected_variance(T, *p) - v) / v

    starts = [x0] if x0 is not None else []
    starts += [(k, float(v[-1]), float(v[0])) for k in (0.5, 2.0, 8.0)]
    best = min((least_squares(resid, np.clip(s, bounds[0], bounds[1]), bounds=bounds) for s in starts), key=lambda r: r.cost)
    return {"kappa": float(best.x[0]), "theta": float(best.x[1]), "v0": float(best.x[2]), "rmse_rel": float(np.sqrt(np.mean(best.fun ** 2)))}


def stability_report(values, lower=None, upper=None):
    x = np.asarray(values, float)
    d = np.diff(x)
    ac = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if len(x) > 2 else float("nan")
    rep = {"median": float(np.median(x)), "p10": float(np.quantile(x, 0.1)), "p90": float(np.quantile(x, 0.9)),
           "median_abs_daily_change_rel": float(np.median(np.abs(d) / np.maximum(np.abs(x[:-1]), 1e-12))),
           "lag1_autocorrelation": ac, "half_life_days": float(np.log(0.5) / np.log(ac)) if 0 < ac < 1 else float("inf")}
    if lower is not None:
        rep["share_at_lower_bound"] = float(np.mean(x <= lower * 1.001))
    if upper is not None:
        rep["share_at_upper_bound"] = float(np.mean(x >= upper * 0.999))
    return rep
