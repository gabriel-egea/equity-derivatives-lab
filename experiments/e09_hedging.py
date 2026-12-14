import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.hedging.dynamic import derman_kamal_std, gamma_scalp, hedge_paths, smile_adjusted_delta
from edlab.methods.montecarlo import gbm_paths, normals
from edlab.risk.book import Book
from edlab.vol.svi import SVI

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
RAW = ROOT / "data" / "raw"


def load():
    spx = np.genfromtxt(RAW / "spx_daily_ohlc.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vix = np.genfromtxt(RAW / "vix_daily.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vmap = dict(zip(vix["date"], vix["close"]))
    keep = np.array([d in vmap for d in spx["date"]])
    spx = spx[keep]
    return spx, np.array([vmap[d] for d in spx["date"]]) / 100.0


def discrete_error(S, vol):
    T = 0.25
    rows = []
    for n in (6, 13, 63, 252, 1008):
        res = hedge_paths(gbm_paths(S, 0.0, 0.0, vol, T, normals(4000, n, rng=np.random.default_rng(n))), S, T, 0.0, vol)
        rows.append({"rebalances": n, "frequency": {6: "every 2 weeks", 13: "weekly", 63: "daily", 252: "4x a day", 1008: "every 30 min"}[n],
                     "std_pct_premium_mc": 100 * res.std / res.premium,
                     "std_pct_premium_derman_kamal": 100 * derman_kamal_std(S, S, T, vol, n) / res.premium})
    return rows


def frontier(vol):
    S, T, half_spread = 100.0, 0.25, 0.0010
    p = gbm_paths(S, 0.0, 0.0, vol, T, normals(3000, 252, rng=np.random.default_rng(7)))
    time_rows, band_rows = [], []
    for every in (1, 2, 4, 8, 16, 32, 63):
        r = hedge_paths(p, S, T, 0.0, vol, cost=half_spread, rebalance_every=every)
        time_rows.append({"rebalance_every_steps": every, "std_pct": 100 * r.std / r.premium, "cost_pct": 100 * r.costs.mean() / r.premium})
    for lam in (0.02, 0.1, 0.5, 2.0, 10.0, 50.0):
        r = hedge_paths(p, S, T, 0.0, vol, cost=half_spread, band="whalley-wilmott", risk_aversion=lam)
        band_rows.append({"risk_aversion": lam, "std_pct": 100 * r.std / r.premium, "cost_pct": 100 * r.costs.mean() / r.premium})
    return time_rows, band_rows


def scalping(spx, vix):
    closes, dates = spx["close"], spx["date"]
    rows = []
    for start in range(0, len(closes) - 21, 21):
        c = closes[start:start + 22]
        out = gamma_scalp(c, c[0], 21 / 252, vix[start])
        rows.append({"start": int(dates[start]), "implied": vix[start], **out, "pnl_pct": 100 * out["pnl"] / out["premium"]})
    pnl = np.array([r["pnl_pct"] for r in rows])
    imp = np.array([r["implied"] for r in rows])
    real = np.array([r["realized_vol"] for r in rows])
    th = np.array([r["gamma_theory_pnl"] for r in rows])
    act = np.array([r["pnl"] for r in rows])
    order = np.argsort(pnl)
    pick = lambda i: {"start": rows[i]["start"], "pnl_pct_premium": pnl[i], "implied": imp[i], "realized": real[i]}
    summary = {"months": len(rows), "mean_pnl_pct_premium": float(pnl.mean()), "median_pnl_pct_premium": float(np.median(pnl)),
               "share_months_profitable": float((pnl > 0).mean()), "mean_implied": float(imp.mean()), "mean_realized": float(real.mean()),
               "corr_pnl_vs_realized_minus_implied": float(np.corrcoef(pnl, real - imp)[0, 1]),
               "corr_actual_vs_gamma_theory": float(np.corrcoef(act, th)[0, 1]),
               "worst_months": [pick(i) for i in order[:3]], "best_months": [pick(i) for i in order[-3:][::-1]]}
    return rows, summary


def smile_delta(spx, vix):
    svi = SVI(**json.loads((OUT / "e04_spx_svi.json").read_text())["params"])
    Tm = json.loads((OUT / "e02_spx_implied_forward.json").read_text())["expiry_years"]
    atm = float(svi.implied_vol(0.0, Tm))
    skew_m = float(svi.dw(0.0) / (2 * atm * Tm))
    T = 21 / 252
    skew = skew_m * math.sqrt(Tm / T)
    lr = np.diff(np.log(spx["close"]))
    dv = np.diff(vix)
    half = len(lr) // 2
    beta_in = float(np.polyfit(lr[:half], dv[:half], 1)[0])
    beta_all = float(np.polyfit(lr, dv, 1)[0])
    closes, dates = spx["close"], spx["date"]
    err_bs, err_mv = [], []
    for start in range(half, len(closes) - 21, 21):
        K = closes[start]
        for i in range(start, start + 21):
            tau, tau_next = T - (i - start) / 252, T - (i - start + 1) / 252
            S0, S1 = closes[i], closes[i + 1]
            v0 = max(vix[i] + skew * math.log(K / S0), 0.03)
            v1 = max(vix[i + 1] + skew * math.log(K / S1), 0.03)
            V0 = bsm_price(S0, K, tau, 0.0, v0)
            V1 = bsm_price(S1, K, max(tau_next, 1e-6), 0.0, v1)
            g = bsm_greeks(S0, K, tau, 0.0, v0)
            d_mv = smile_adjusted_delta(g["delta"], g["vega"], S0, beta_in - skew)
            err_bs.append(V1 - V0 - g["delta"] * (S1 - S0))
            err_mv.append(V1 - V0 - d_mv * (S1 - S0))
    err_bs, err_mv = np.array(err_bs), np.array(err_mv)
    g = bsm_greeks(7000.0, 7000.0, T, 0.0, 0.2)
    return {"svi_atm_skew_march_per_unit_logmoneyness": skew_m, "one_month_skew_sqrt_time_scaled": skew,
            "beta_vix_on_log_return_first_half": beta_in, "beta_vix_on_log_return_full": beta_all,
            "skew_stickiness_ratio": beta_all / skew,
            "fixed_strike_vol_change_per_1pct_rally_vol_pts": (beta_all - skew) * 0.01 * 100,
            "atm_1m_call_bs_delta": float(g["delta"]),
            "atm_1m_call_min_variance_delta": float(smile_adjusted_delta(g["delta"], g["vega"], 7000.0, beta_all - skew)),
            "out_of_sample_daily_hedge_error_std_bs": float(err_bs.std()), "out_of_sample_daily_hedge_error_std_mv": float(err_mv.std()),
            "variance_reduction_pct": float(100 * (1 - err_mv.var() / err_bs.var())), "test_days": int(len(err_bs))}


def gap_risk(spx, vix):
    S, v, T = 7000.0, 0.20, 21 / 252
    delta_only = Book(S, 0.0, 0.0).add(S, T, "put", -100, v).delta_hedge()
    gg = bsm_greeks(S, S, T, 0.0, v, 0.0, "put")["gamma"]
    hg = bsm_greeks(S, 0.95 * S, 3 * T, 0.0, v, 0.0, "put")["gamma"]
    dg = Book(S, 0.0, 0.0).add(S, T, "put", -100, v).add(0.95 * S, 3 * T, "put", 100 * gg / hg, v).delta_hedge()
    prem = 100 * bsm_price(S, S, T, 0.0, v, 0.0, "put")
    gaps = np.log(spx["open"][1:] / spx["close"][:-1])
    worst = np.argsort(gaps)[:5]
    rows = []
    shocks = [(-0.03, 0.0, "-3%"), (-0.05, 0.0, "-5%"), (-0.10, 0.0, "-10%"), (-0.20, 0.0, "-20%"), (-0.10, 0.15, "-10% and vol +15 pts")]
    shocks += [(float(np.expm1(gaps[i])), float(vix[i + 1] - vix[i]), f"gap {spx['date'][i + 1]}") for i in worst]
    for move, dvol, label in shocks:
        S1 = S * (1 + move)
        rows.append({"scenario": label, "spot_move_pct": 100 * move, "vol_change_pts": 100 * dvol,
                     "delta_hedged_pnl_pct_premium": 100 * (delta_only.value(S1, dvol) - delta_only.value()) / prem,
                     "delta_gamma_hedged_pnl_pct_premium": 100 * (dg.value(S1, dvol) - dg.value()) / prem})
    return rows


def main():
    spx, vix = load()
    summary = {"discrete_hedging_error": discrete_error(7000.0, 0.195)}
    t_rows, b_rows = frontier(0.2)
    summary["cost_risk_frontier_single_stock_10bp"] = {"time_based": t_rows, "whalley_wilmott": b_rows}
    s_rows, summary["gamma_scalping_spx_2004_2026"] = scalping(spx, vix)
    summary["smile_adjusted_delta"] = smile_delta(spx, vix)
    summary["gap_risk"] = gap_risk(spx, vix)
    OUT.mkdir(exist_ok=True)
    (OUT / "e09_hedging.json").write_text(json.dumps(summary, indent=2, default=float))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].plot([r["cost_pct"] for r in t_rows], [r["std_pct"] for r in t_rows], "o-", label="fixed time step")
    ax[0].plot([r["cost_pct"] for r in b_rows], [r["std_pct"] for r in b_rows], "s-", label="Whalley-Wilmott band")
    ax[0].set_xlabel("expected cost (% of premium)")
    ax[0].set_ylabel("P&L standard deviation (% of premium)")
    ax[0].set_title("Hedging a 3-month ATM call, 10 bp half-spread")
    ax[0].legend()
    real = np.array([r["realized_vol"] for r in s_rows])
    imp = np.array([r["implied"] for r in s_rows])
    pnl = np.array([r["pnl_pct"] for r in s_rows])
    ax[1].scatter(100 * (real - imp), pnl, s=8, alpha=0.6)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].axvline(0, color="k", lw=0.6)
    ax[1].set_xlabel("realized minus implied (VIX) vol, points")
    ax[1].set_ylabel("long straddle, delta hedged daily: P&L % of premium")
    ax[1].set_title("Gamma scalping the S&P 500, 2004 to 2026, monthly")
    fig.tight_layout()
    fig.savefig(OUT / "e09_hedging.png", dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if k != "cost_risk_frontier_single_stock_10bp"}, indent=1, default=float))
    print(json.dumps(summary["cost_risk_frontier_single_stock_10bp"], indent=0))


if __name__ == "__main__":
    main()
