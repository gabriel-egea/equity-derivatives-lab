import json
import math
import time
from pathlib import Path

import numpy as np

from edlab.formulas.black import bsm_price
from edlab.methods.fourier import cf_heston, cos_price
from edlab.methods.montecarlo_adv import (andersen_broadie_upper, clip_and_rescale, gbm_paths_matrix, heston_conditional_call,
                                          heston_paths, importance_sampled_put, longstaff_schwartz_apply, longstaff_schwartz_fit,
                                          nearest_correlation)
from edlab.vol.implied import implied_vol_black
from edlab.vol.svi import SVI

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SOFR = 0.0391


def heston_schemes():
    e02 = json.loads((OUT / "e02_spx_implied_forward.json").read_text())
    p = json.loads((OUT / "e13_fourier_models.json").read_text())["models"]["Heston"]["params"]
    F, T, r = e02["implied_forward"], e02["expiry_years"], e02["implied_rate"]
    S0, df = F * math.exp(-r * T), math.exp(-r * T)
    k, th, xi, rho, v0 = p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"]
    K = np.array([0.8, 0.9, 1.0, 1.1]) * F
    phi = cf_heston(k, th, xi, rho, v0, T)
    ref = cos_price(phi, F, K, T, df, N=1024)
    ref_put = ref - df * (F - K)
    ref_vol = [implied_vol_black(c, F, kk, T, df) for c, kk in zip(ref, K)]
    rows = []
    for scheme in ("full_truncation", "qe"):
        for n in (4, 13, 63, 252):
            t0 = time.perf_counter()
            S, v, iv = heston_paths(S0, v0, k, th, xi, rho, r, T, n, 100_000, scheme=scheme, seed=7)
            el = time.perf_counter() - t0
            prices = np.array([df * np.maximum(kk - S, 0).mean() if kk < F else df * np.maximum(S - kk, 0).mean() for kk in K])
            refs = np.where(K < F, ref_put, ref)
            vols = [implied_vol_black(pz, F, kk, T, df, "put" if kk < F else "call") for pz, kk in zip(prices, K)]
            rows.append({"scheme": scheme, "steps": n, "seconds": el,
                         "vol_error_pts": {f"{kk / F:.1f}": float(100 * (vv - rv)) for kk, vv, rv in zip(K, vols, ref_vol)},
                         "price_error": {f"{kk / F:.1f}": float(pz - rz) for kk, pz, rz in zip(K, prices, refs)}})
    S, v, iv = heston_paths(S0, v0, k, th, xi, rho, r, T, 63, 20_000, seed=8)
    cond = heston_conditional_call(S0, K, v0, k, th, xi, rho, r, T, v, iv)
    plain = np.array([df * np.maximum(S - kk, 0) for kk in K])
    return {"params": p, "feller_ratio_2kappa_theta_over_xi2": 2 * k * th / xi ** 2, "reference_vols": ref_vol, "schemes": rows,
            "conditional_mc_variance_reduction": {f"{kk / F:.1f}": float(plain[i].var() / cond[i].var()) for i, kk in enumerate(K)}}


def lsm_spy():
    e12 = json.loads((OUT / "e12_pde.json").read_text())["american_spy_puts"]
    T = json.loads((OUT / "e02_spx_implied_forward.json").read_text())["expiry_years"]
    S0 = e12["spot"]
    out = []
    for row in e12["rows"]:
        if row["moneyness"] not in (0.9, 1.0, 1.1):
            continue
        K, vol = row["strike"], row["vol"]
        n = 64
        t0 = time.perf_counter()
        paths = gbm_paths_matrix(S0, SOFR, 0.012, vol, T, n, 200_000, seed=1)
        _, coefs = longstaff_schwartz_fit(paths, K, SOFR, T / n)
        val = longstaff_schwartz_apply(gbm_paths_matrix(S0, SOFR, 0.012, vol, T, n, 200_000, seed=2), K, SOFR, T / n, coefs)
        el = time.perf_counter() - t0
        n_b = 12
        pb = gbm_paths_matrix(S0, SOFR, 0.012, vol, T, n_b, 100_000, seed=3)
        _, cb = longstaff_schwartz_fit(pb, K, SOFR, T / n_b)
        lower_b = longstaff_schwartz_apply(gbm_paths_matrix(S0, SOFR, 0.012, vol, T, n_b, 100_000, seed=4), K, SOFR, T / n_b, cb).mean()
        upper_b, se_b = andersen_broadie_upper(S0, K, SOFR, 0.012, vol, T, n_b, cb, n_outer=300, n_inner=150)
        out.append({"moneyness": row["moneyness"], "pde_american": row["american"], "european": row["european"],
                    "lsm_64_dates": float(val.mean()), "lsm_se": float(val.std() / math.sqrt(len(val))), "lsm_seconds": el,
                    "lsm_share_of_early_exercise_premium_captured": float((val.mean() - row["european"]) / row["early_exercise_premium"]),
                    "weekly_bermudan_lower": float(lower_b), "weekly_bermudan_upper": upper_b, "upper_se": se_b,
                    "duality_gap": float(upper_b - lower_b)})
    return out


def importance():
    e02 = json.loads((OUT / "e02_spx_implied_forward.json").read_text())
    svi = SVI(**json.loads((OUT / "e04_spx_svi.json").read_text())["params"])
    F, T, r = e02["implied_forward"], e02["expiry_years"], e02["implied_rate"]
    S0 = F * math.exp(-r * T)
    rows = []
    for m in (0.8, 0.7, 0.6, 0.5):
        K = m * F
        vol = float(svi.implied_vol(math.log(m), T))
        exact = float(bsm_price(S0, K, T, r, vol, r - math.log(F / S0) / T, "put"))
        q = r - math.log(F / S0) / T
        p_is, se_is = importance_sampled_put(S0, K, T, r, vol, q, n=100_000, seed=1)
        p_pl, se_pl = importance_sampled_put(S0, K, T, r, vol, q, n=100_000, shift=0.0, seed=1)
        rows.append({"strike_over_forward": m, "vol": vol, "exact": exact, "plain_mc": p_pl, "plain_se": se_pl,
                     "importance_sampled": p_is, "is_se": se_is, "paths_saved_factor": float((se_pl / se_is) ** 2)})
    return rows


def correlations():
    names = ["S&P 500", "Euro Stoxx 50", "Nikkei 225", "Hang Seng", "MSCI EM"]
    marks = np.array([[1.00, 0.85, 0.30, 0.25, 0.70],
                      [0.85, 1.00, 0.35, 0.30, 0.20],
                      [0.30, 0.35, 1.00, 0.60, 0.65],
                      [0.25, 0.30, 0.60, 1.00, 0.95],
                      [0.70, 0.20, 0.65, 0.95, 1.00]])
    X = nearest_correlation(marks)
    C = clip_and_rescale(marks)
    return {"assets": names, "note": "illustrative desk marks, entered pair by pair",
            "min_eigenvalue_marks": float(np.linalg.eigvalsh(marks).min()), "min_eigenvalue_repaired": float(np.linalg.eigvalsh(X).min()),
            "frobenius_distance_higham": float(np.linalg.norm(X - marks)), "frobenius_distance_clip_rescale": float(np.linalg.norm(C - marks)),
            "largest_change_higham": float(np.abs(X - marks).max()), "repaired": np.round(X, 3).tolist()}


def main():
    summary = {"heston_schemes_spx": heston_schemes(), "lsm_spy_puts": lsm_spy(), "importance_sampling_spx_puts": importance(),
               "correlation_repair": correlations()}
    (OUT / "e15_monte_carlo_advanced.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
