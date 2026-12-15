import json
import math
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.exotics.models import SSVISurface, simulate_bates, simulate_black, simulate_local_vol, time_grid
from edlab.exotics.products import (autocallable, barrier_reverse_convertible, capital_protected_note, cliquet,
                                    down_and_out_put, expected_life, forward_start_call, one_touch_down, solve_linear_parameter)
from edlab.formulas.black import bsm_price
from edlab.vol.implied import implied_vol_black
from edlab.vol.ssvi import SSVI

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
N_PATHS = 60_000
FUNDING = 0.005
ISSUE_PRICE = 0.98


def setup():
    e16 = json.loads((OUT / "e16_spx_surface.json").read_text())
    ts = e16["term_structure"]
    T = ts[-1]["years"]
    r = ts[-1]["implied_rate"]
    S0 = 6988.5
    q = r - math.log(ts[-1]["forward"] / S0) / T
    p = e16["ssvi"]["params"]
    surface = SSVISurface(SSVI(p["rho"], p["eta"], p["gamma"]), [x["years"] for x in ts], [x["theta"] for x in e16["ssvi"]["slices"]], S0, r, q)
    return e16, S0, r, q, T, surface


def simulate_all(e16, S0, r, q, T, surface, grid):
    h = e16["heston_joint_calibration"]["params"]
    b = e16["bates_joint_calibration"]["params"]
    atm = float(surface.implied_vol(surface.forward(T), T))
    out = {}
    t0 = time.perf_counter()
    out["Black (flat 1y ATM vol)"] = simulate_black(S0, r, q, atm, grid, N_PATHS, seed=1)
    out["Local vol (SSVI)"] = simulate_local_vol(surface, grid, N_PATHS, seed=2)
    out["Heston"] = simulate_bates(S0, r, q, h["kappa"], h["theta"], h["xi"], h["rho"], h["v0"], grid, N_PATHS, seed=3)
    out["Bates"] = simulate_bates(S0, r, q, b["kappa"], b["theta"], b["xi"], b["rho"], b["v0"], grid, N_PATHS,
                                  lam=b["lambda"], mu_j=b["mu_j"], sigma_j=b["sigma_j"], seed=4)
    return out, atm, time.perf_counter() - t0


def main():
    e16, S0, r, q, T, surface = setup()
    obs = [x["years"] for x in e16["term_structure"]][1:]
    quarterly = [T / 4, T / 2, 3 * T / 4, T]
    monthly = list(np.linspace(T / 12, T, 12))
    grid = time_grid(T, 252, extra=quarterly + monthly + [0.5068493150684932])
    paths, atm, elapsed = simulate_all(e16, S0, r, q, T, surface, grid)
    df = math.exp(-r * T)
    results = {"setup": {"spot": S0, "rate": r, "dividend_yield": q, "maturity": T, "atm_vol_1y": atm, "paths": N_PATHS,
                         "steps": len(grid) - 1, "simulation_seconds": elapsed, "issuer_funding_spread": FUNDING, "issue_price": ISSUE_PRICE}}
    calib = {}
    for name, p in paths.items():
        row = {}
        for m in (0.8, 1.0, 1.1):
            K = m * S0
            kind = "put" if m < 1 else "call"
            pay = np.maximum(K - p[:, -1], 0) if kind == "put" else np.maximum(p[:, -1] - K, 0)
            v = df * pay.mean()
            row[f"{m:.1f}"] = float(100 * (implied_vol_black(v, surface.forward(T), K, T, df, kind) - surface.implied_vol(K, T)))
        calib[name] = row
    results["vanilla_check_vol_error_pts_vs_ssvi_1y"] = calib
    prod = {}
    for name, p in paths.items():
        ac = lambda c, p=p: autocallable(p, grid, quarterly, c, r, funding=FUNDING).mean()
        brc = lambda c, p=p: barrier_reverse_convertible(p, grid, c, r, funding=FUNDING).mean()
        cpn = lambda x, p=p: capital_protected_note(p, grid, x, r, funding=FUNDING).mean()
        prod[name] = {
            "down_and_out_put_100_80_pct_spot": float(100 * down_and_out_put(p, grid, S0, 0.8 * S0, r).mean() / S0),
            "one_touch_down_80_pct": float(100 * one_touch_down(p, grid, 0.8 * S0, r).mean()),
            "forward_start_atm_call_jun_to_dec_pct": float(100 * forward_start_call(p, grid, 0.5068493150684932, r).mean()),
            "cliquet_monthly_cap2_floor0_pct": float(100 * cliquet(p, grid, monthly, r).mean()),
            "autocall_quarterly_coupon_pa": float(4 * solve_linear_parameter(ac, ISSUE_PRICE, 0.0, 0.05)),
            "autocall_expected_life_years": float(expected_life(p, grid, quarterly).mean()),
            "autocall_prob_capital_loss": float(np.mean(autocallable(p, grid, quarterly, 0.0, 0.0) < 0.999)),
            "brc_60_coupon_pa": float(solve_linear_parameter(brc, ISSUE_PRICE, 0.0, 0.2) / T),
            "brc_prob_knock_in": float(np.mean(p.min(axis=1) / S0 <= 0.6)),
            "capital_protected_participation": float(solve_linear_parameter(cpn, ISSUE_PRICE, 0.0, 1.0)),
        }
    results["products"] = prod
    keys = list(next(iter(prod.values())).keys())
    results["model_dispersion"] = {k: {"min": min(v[k] for v in prod.values()), "max": max(v[k] for v in prod.values())} for k in keys}
    pb = paths["Black (flat 1y ATM vol)"]
    base = autocallable(pb, grid, quarterly, prod["Black (flat 1y ATM vol)"]["autocall_quarterly_coupon_pa"] / 4, r, funding=FUNDING).mean()
    sens = {}
    c = prod["Black (flat 1y ATM vol)"]["autocall_quarterly_coupon_pa"] / 4
    for label, kw in (("vol +1pt", dict(vol=atm + 0.01)), ("dividend yield +0.5%", dict(q=q + 0.005)), ("rate +0.5%", dict(r=r + 0.005))):
        args = dict(S0=S0, r=r, q=q, vol=atm)
        args.update(kw)
        pp = simulate_black(args["S0"], args["r"], args["q"], args["vol"], grid, N_PATHS, seed=1)
        sens[label] = float(100 * (autocallable(pp, grid, quarterly, c, args["r"], funding=FUNDING).mean() - base))
    results["autocall_note_value_change_pct_black"] = sens
    (OUT / "e18_exotics_structured.json").write_text(json.dumps(results, indent=2, default=float))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = ["DO put", "one-touch 80%", "fwd-start call", "cliquet", "autocall coupon", "BRC coupon", "CPN participation"]
    ks = ["down_and_out_put_100_80_pct_spot", "one_touch_down_80_pct", "forward_start_atm_call_jun_to_dec_pct", "cliquet_monthly_cap2_floor0_pct",
          "autocall_quarterly_coupon_pa", "brc_60_coupon_pa", "capital_protected_participation"]
    x = np.arange(len(ks))
    for j, (name, v) in enumerate(prod.items()):
        base_vals = np.array([prod["Local vol (SSVI)"][k] for k in ks])
        ax.bar(x + 0.2 * (j - 1.5), [v[k] / b for k, b in zip(ks, base_vals)], 0.2, label=name)
    ax.axhline(1.0, color="k", lw=0.6)
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylabel("ratio to the local vol value")
    ax.set_title("Same SPX surface, four models: exotic prices and structured terms")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e18_exotics_structured.png", dpi=130)
    print(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
