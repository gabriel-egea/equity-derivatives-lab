import json
import math
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.formulas.black import bsm_price
from edlab.methods.pde import black_scholes_pde, dupire_forward_pde
from edlab.methods.trees import binomial
from edlab.vol.implied import implied_vol_black
from edlab.vol.svi import SVI, black_call_from_svi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SOFR = 0.0391


def market():
    e02 = json.loads((OUT / "e02_spx_implied_forward.json").read_text())
    svi = SVI(**json.loads((OUT / "e04_spx_svi.json").read_text())["params"])
    return e02["implied_forward"], e02["expiry_years"], e02["implied_rate"], svi


def convergence(F, T, r, svi):
    S0 = F * math.exp(-r * T)
    K = round(F / 5) * 5
    vol = float(svi.implied_vol(math.log(K / F), T))
    exact = float(bsm_price(S0, K, T, r, vol))
    rows = []
    for n in (25, 50, 100, 200, 400, 800):
        row = {"n": n}
        for label, kw in (("cn_rannacher", {}), ("cn_plain", {"rannacher_steps": 0}), ("implicit", {"scheme": "implicit"})):
            t0 = time.perf_counter()
            p = black_scholes_pde(S0, K, T, r, vol, 0.0, "call", n_space=n, n_time=n, **kw).price
            row[label + "_error"] = p - exact
            row[label + "_ms"] = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        row["lr_tree_error"] = binomial(S0, K, T, r, vol, 0.0, "call", N=n | 1, scheme="lr") - exact
        row["lr_tree_ms"] = 1000 * (time.perf_counter() - t0)
        rows.append(row)
    return {"spot": S0, "strike": K, "vol": vol, "exact": exact, "rows": rows}


def american_spy(F, T, r_unused, svi):
    S0 = F / 10 * math.exp(-SOFR * T) * math.exp(0.012 * T)
    rows = []
    for m in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2):
        K = round(m * S0)
        vol = float(svi.implied_vol(math.log(K / (S0 * math.exp((SOFR - 0.012) * T))), T))
        am = black_scholes_pde(S0, K, T, SOFR, vol, 0.012, "put", american=True, n_space=600, n_time=600)
        eu = float(bsm_price(S0, K, T, SOFR, vol, 0.012, "put"))
        S = am.grid
        exercise = S[(am.values <= np.maximum(K - S, 0) + 1e-8) & (S < K)]
        rows.append({"strike": K, "moneyness": m, "vol": vol, "american": am.price, "european": eu,
                     "early_exercise_premium": am.price - eu, "premium_pct_of_european": 100 * (am.price - eu) / eu,
                     "exercise_boundary_today": float(exercise.max()) if exercise.size else None})
    return {"spot": S0, "rate": SOFR, "dividend_yield": 0.012, "rows": rows}


def dividend_call():
    S0, K, T, r, vol, D = 680.0, 500.0, 0.25, SOFR, 0.2, 2.0
    out = {}
    for days_before in (5, 21, 42):
        td = T - days_before / 365
        am = black_scholes_pde(S0, K, T, r, vol, 0.0, "call", american=True, dividends=[(td, D)], n_space=600, n_time=600).price
        eu = black_scholes_pde(S0, K, T, r, vol, 0.0, "call", dividends=[(td, D)], n_space=600, n_time=600).price
        tau = days_before / 365
        out[f"ex_div_{days_before}_days_before_expiry"] = {"american": am, "european": eu, "premium": am - eu,
                                                           "rule_D_gt_K(1-e^-r tau)": D > K * (1 - math.exp(-r * tau)),
                                                           "interest_on_strike": K * (1 - math.exp(-r * tau))}
    return out


def dupire_svi(F, T, r, svi):
    S0 = F * math.exp(-r * T)

    def local_vol(K, t):
        t = max(t, 1e-4)
        k = np.log(K / (S0 * math.exp(r * t)))
        ws = svi.total_variance(k)
        w1 = svi.dw(k)
        w2 = svi.d2w(k)
        dwdT = ws / T
        denom = 1 - k * w1 / ws + 0.25 * (-0.25 * (t / T) ** 2 * w1 ** 2 - (t / T) * w1 ** 2 / ws + k ** 2 * w1 ** 2 / ws ** 2) + 0.5 * (t / T) * w2
        return np.sqrt(np.clip(dwdT / np.maximum(denom, 1e-6), 1e-4, 4.0))

    t0 = time.perf_counter()
    K, C = dupire_forward_pde(S0, T, r, 0.0, local_vol, k_max_mult=3.0, n_space=800, n_time=400)
    elapsed = time.perf_counter() - t0
    df = math.exp(-r * T)
    strikes = np.arange(0.7, 1.31, 0.05) * F
    rows = []
    for Kx in strikes:
        pde = float(np.interp(Kx, K, C))
        target = float(black_call_from_svi(svi, F, Kx, T, df))
        iv_pde = implied_vol_black(pde, F, Kx, T, df)
        iv_svi = float(svi.implied_vol(math.log(Kx / F), T))
        rows.append({"strike_over_forward": float(Kx / F), "svi_vol": iv_svi, "dupire_pde_vol": float(iv_pde),
                     "error_vol_pts": float(100 * (iv_pde - iv_svi))})
    lv = local_vol(strikes, T / 2)
    return {"solve_seconds": elapsed, "rows": rows, "max_abs_error_vol_pts": max(abs(r["error_vol_pts"]) for r in rows),
            "local_vol_at_half_maturity": dict(zip([f"{x:.2f}" for x in strikes / F], lv.round(4).tolist()))}


def main():
    F, T, r, svi = market()
    summary = {"convergence_spx_atm_call": convergence(F, T, r, svi), "american_spy_puts": american_spy(F, T, r, svi),
               "american_call_discrete_dividend": dividend_call(), "dupire_forward_pde_spx_march": dupire_svi(F, T, r, svi)}
    OUT.mkdir(exist_ok=True)
    (OUT / "e12_pde.json").write_text(json.dumps(summary, indent=2, default=float))
    conv = summary["convergence_spx_atm_call"]["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    n = [c["n"] for c in conv]
    for key, lab in (("cn_rannacher_error", "Crank-Nicolson + Rannacher"), ("cn_plain_error", "Crank-Nicolson"), ("implicit_error", "fully implicit"), ("lr_tree_error", "Leisen-Reimer tree")):
        ax[0].loglog(n, [abs(c[key]) + 1e-12 for c in conv], "o-", label=lab)
    ax[0].set_xlabel("grid points = time steps (tree steps)")
    ax[0].set_ylabel("absolute error (index points)")
    ax[0].set_title("ATM SPX March 2027 call")
    ax[0].legend(fontsize=8)
    d = summary["dupire_forward_pde_spx_march"]["rows"]
    ax[1].plot([x["strike_over_forward"] for x in d], [100 * x["svi_vol"] for x in d], "-", label="SVI fit to market")
    ax[1].plot([x["strike_over_forward"] for x in d], [100 * x["dupire_pde_vol"] for x in d], "o", label="one Dupire forward PDE solve")
    ax[1].set_xlabel("strike / forward")
    ax[1].set_ylabel("implied vol (%)")
    ax[1].set_title("Whole SPX smile from one forward PDE")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "e12_pde.png", dpi=130)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
