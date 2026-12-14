import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.formulas.black import bsm_price
from edlab.formulas.exotics import (arithmetic_asian_levy, barone_adesi_whaley, bjerksund_stensland_2002, cash_or_nothing,
                                    chooser, compound, double_barrier_call, geometric_asian, lookback_floating, no_touch)
from edlab.methods.pde import black_scholes_pde
from edlab.vol.svi import SVI, black_call_from_svi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SOFR = 0.0391


def market():
    e02 = json.loads((OUT / "e02_spx_implied_forward.json").read_text())
    svi = SVI(**json.loads((OUT / "e04_spx_svi.json").read_text())["params"])
    F, T, r = e02["implied_forward"], e02["expiry_years"], e02["implied_rate"]
    return F, T, r, F * math.exp(-r * T), svi


def local_vol_fn(svi, S0, r, T):
    def lv(K, t):
        t = max(t, 1e-4)
        k = np.log(np.maximum(K, 1e-8) / (S0 * math.exp(r * t)))
        ws, w1, w2 = svi.total_variance(k), svi.dw(k), svi.d2w(k)
        denom = 1 - k * w1 / ws + 0.25 * (-0.25 * (t / T) ** 2 * w1 ** 2 - (t / T) * w1 ** 2 / ws + k ** 2 * w1 ** 2 / ws ** 2) + 0.5 * (t / T) * w2
        return np.sqrt(np.clip((ws / T) / np.maximum(denom, 1e-6), 1e-4, 4.0))
    return lv


def digitals(F, T, r, S0, svi):
    df = math.exp(-r * T)
    lv = local_vol_fn(svi, S0, r, T)
    rows = []
    for m in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1):
        K = m * F
        vol = float(svi.implied_vol(math.log(m), T))
        flat = cash_or_nothing(S0, K, T, r, vol)
        h = 1e-3 * F
        smile = float(-(black_call_from_svi(svi, F, K + h, T, df) - black_call_from_svi(svi, F, K - h, T, df)) / (2 * h))
        pde = black_scholes_pde(S0, K, T, r, 0.0, 0.0, "digital-call", vol_fn=lv, n_space=800, n_time=400, s_max_mult=3.0).price
        rows.append({"strike_over_forward": m, "strike_vol": vol, "digital_flat_vol_pct": 100 * flat, "digital_with_skew_pct": 100 * smile,
                     "digital_local_vol_pde_pct": 100 * pde, "skew_adjustment_pct_points": 100 * (smile - flat)})
    return rows


def touches(F, T, r, S0, svi):
    lv = local_vol_fn(svi, S0, r, T)
    atm = float(svi.implied_vol(0.0, T))
    rows = []
    for m in (0.95, 0.9, 0.85, 0.8, 0.7):
        H = m * S0
        k = math.log(H / F)
        vol_h = float(svi.implied_vol(k, T))
        nt_atm = no_touch(S0, H, T, r, atm)
        nt_h = no_touch(S0, H, T, r, vol_h)
        nt_lv = black_scholes_pde(S0, H, T, r, 0.0, 0.0, "digital-call", barrier=H, barrier_type="down-and-out",
                                  vol_fn=lv, n_space=800, n_time=400, s_max_mult=3.0).price
        df = math.exp(-r * T)
        rows.append({"barrier_over_spot": m, "vol_at_barrier": vol_h,
                     "one_touch_atm_vol_pct": 100 * (df - nt_atm), "one_touch_barrier_vol_pct": 100 * (df - nt_h),
                     "one_touch_local_vol_pct": 100 * (df - nt_lv)})
    return rows


def sheet(F, T, r, S0, svi):
    atm = float(svi.implied_vol(0.0, T))
    q = r - math.log(F / S0) / T
    van = float(bsm_price(S0, S0, T, r, atm, q))
    out = {"spot": S0, "atm_vol": atm, "vanilla_atm_call": van}
    items = {
        "Asian call, 13 weekly fixings (Levy)": arithmetic_asian_levy(S0, S0, T, r, atm, q, n_fixings=13),
        "Asian call, geometric continuous": geometric_asian(S0, S0, T, r, atm, q),
        "Lookback call, floating strike": lookback_floating(S0, S0, T, r, atm, q, "call"),
        "Lookback put, floating strike": lookback_floating(S0, S0, T, r, atm, q, "put"),
        "Chooser, choose in 1 month": chooser(S0, S0, T, 1 / 12, r, atm, q),
        "Straddle (for comparison)": van + float(bsm_price(S0, S0, T, r, atm, q, "put")),
        "Call on a 3-month ATM call, strike 2% of spot, 1 month": compound(S0, 0.02 * S0, S0, 1 / 12, T, r, atm, q),
        "Double knock-out call, 85%-115%": double_barrier_call(S0, S0, 0.85 * S0, 1.15 * S0, T, r, atm, q),
    }
    out["prices"] = {k: {"index_points": float(v), "pct_of_spot": float(100 * v / S0), "ratio_to_vanilla": float(v / van)} for k, v in items.items()}
    return out


def american_approx():
    S0 = json.loads((OUT / "e12_pde.json").read_text())["american_spy_puts"]
    rows = []
    for row in S0["rows"]:
        baw = barone_adesi_whaley(S0["spot"], row["strike"], json.loads((OUT / "e02_spx_implied_forward.json").read_text())["expiry_years"], SOFR, row["vol"], 0.012)
        bs = bjerksund_stensland_2002(S0["spot"], row["strike"], json.loads((OUT / "e02_spx_implied_forward.json").read_text())["expiry_years"], SOFR, row["vol"], 0.012)
        rows.append({"moneyness": row["moneyness"], "pde": row["american"], "baw": baw, "bs2002": bs,
                     "baw_error_pct_of_premium": 100 * (baw - row["american"]) / max(row["early_exercise_premium"], 1e-9),
                     "bs2002_error_pct_of_premium": 100 * (bs - row["american"]) / max(row["early_exercise_premium"], 1e-9)})
    return rows


def main():
    F, T, r, S0, svi = market()
    summary = {"digitals": digitals(F, T, r, S0, svi), "one_touch_down": touches(F, T, r, S0, svi),
               "exotics_sheet_atm_vol": sheet(F, T, r, S0, svi), "american_approximations_spy_puts": american_approx()}
    (OUT / "e14_exotics.json").write_text(json.dumps(summary, indent=2, default=float))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    d = summary["digitals"]
    x = [r_["strike_over_forward"] for r_ in d]
    ax[0].plot(x, [r_["digital_flat_vol_pct"] for r_ in d], "o-", label="Black at the strike's vol")
    ax[0].plot(x, [r_["digital_with_skew_pct"] for r_ in d], "s-", label="with skew (−dC/dK on SVI)")
    ax[0].plot(x, [r_["digital_local_vol_pde_pct"] for r_ in d], "x", label="local vol PDE")
    ax[0].set_xlabel("strike / forward")
    ax[0].set_ylabel("digital call price (% of payout)")
    ax[0].set_title("SPX March 2027 digitals")
    ax[0].legend(fontsize=8)
    t = summary["one_touch_down"]
    xb = [r_["barrier_over_spot"] for r_ in t]
    ax[1].plot(xb, [r_["one_touch_atm_vol_pct"] for r_ in t], "o-", label="Black, ATM vol")
    ax[1].plot(xb, [r_["one_touch_barrier_vol_pct"] for r_ in t], "s-", label="Black, vol at the barrier")
    ax[1].plot(xb, [r_["one_touch_local_vol_pct"] for r_ in t], "^-", label="local vol PDE")
    ax[1].set_xlabel("barrier / spot")
    ax[1].set_ylabel("down one-touch (% of payout)")
    ax[1].set_title("Barrier model risk")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e14_exotics.png", dpi=130)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
