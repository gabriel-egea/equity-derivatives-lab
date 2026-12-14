import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.marketmaking.quoting import box_rates
from edlab.marketmaking.simulation import (glosten_milgrom_path, informed_flow_expected_pnl, pin_risk,
                                           simulate_avellaneda_stoikov, simulate_informed_flow, simulate_option_market_maker)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
RAW = ROOT / "data" / "raw"
SOFR = 0.0391


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return float("nan")


def real_box_rates():
    T = json.loads((OUT / "e02_spx_implied_forward.json").read_text())["expiry_years"]
    rows = list(csv.DictReader(open(RAW / "spx_20261214_exp20270319.csv")))
    calls = {num(r["strike"]): r for r in rows if r["kind"] == "C" and r["contract"].startswith("SPX2")}
    puts = {num(r["strike"]): r for r in rows if r["kind"] == "P" and r["contract"].startswith("SPX2")}
    e02 = json.loads((OUT / "e02_spx_implied_forward.json").read_text())
    F, DF = e02["implied_forward"], e02["implied_discount_factor"]

    def clean(d, k):
        b, a = num(d[k]["bid"]), num(d[k]["ask"])
        return b > 0.5 and a > b and (a - b) / (0.5 * (a + b)) < 0.1

    def parity_ok(k):
        c = 0.5 * (num(calls[k]["bid"]) + num(calls[k]["ask"]))
        p = 0.5 * (num(puts[k]["bid"]) + num(puts[k]["ask"]))
        width = num(calls[k]["ask"]) - num(calls[k]["bid"]) + num(puts[k]["ask"]) - num(puts[k]["bid"])
        return abs(c - p - DF * (F - k)) < width

    both = [k for k in set(calls) & set(puts) if 0.6 * F < k < 1.3 * F and clean(calls, k) and clean(puts, k)]
    K = np.array(sorted(k for k in both if parity_ok(k)))
    get = lambda d, f: np.array([num(d[k][f]) for k in K])
    out = box_rates(K, get(calls, "bid"), get(calls, "ask"), get(puts, "bid"), get(puts, "ask"), T, min_width=1000.0)
    lend, borrow = out["lend_rate"], out["borrow_rate"]
    best_lend = np.nanargmax(np.where(np.isfinite(lend), lend, -np.inf))
    best_borrow = np.nanargmin(np.where(np.isfinite(borrow), borrow, np.inf))
    return {"expiry_years": T, "strikes_with_clean_quotes": len(both), "strikes_consistent_with_parity": int(len(K)), "strike_pairs_at_least_1000_wide": int(len(lend)),
            "best_lending_rate": float(lend[best_lend]), "best_lending_box": [float(out["k_low"][best_lend]), float(out["k_high"][best_lend])],
            "best_borrowing_rate": float(borrow[best_borrow]), "best_borrowing_box": [float(out["k_low"][best_borrow]), float(out["k_high"][best_borrow])],
            "median_lending_rate": float(np.nanmedian(lend)), "median_borrowing_rate": float(np.nanmedian(borrow)),
            "sofr": SOFR, "arbitrage_free": bool(lend[best_lend] <= borrow[best_borrow])}


def load_history():
    spx = np.genfromtxt(RAW / "spx_daily_ohlc.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vix = np.genfromtxt(RAW / "vix_daily.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vmap = dict(zip(vix["date"], vix["close"]))
    keep = np.array([d in vmap for d in spx["date"]])
    spx = spx[keep]
    return spx["date"], spx["close"], np.array([vmap[d] for d in spx["date"]]) / 100.0


def option_mm(dates, spot, vix):
    skew = json.loads((OUT / "e09_hedging.json").read_text())["smile_adjusted_delta"]["one_month_skew_sqrt_time_scaled"]
    out = {}
    series = {}
    for label, k in (("no inventory skew", 0.0), ("skew 0.5 vol pt per 10k vega", 5e-7), ("skew 1 vol pt per 10k vega", 1e-6)):
        daily = simulate_option_market_maker(spot, vix, skew, skew_per_vega=k, seed=11)
        edge = np.array([d["edge"] for d in daily]) * 100
        inv = np.array([d["inventory_pnl"] for d in daily]) * 100
        vega = np.array([d["vega_inventory"] for d in daily]) * 100
        tot = edge + inv
        worst = np.argsort(tot)[:3]
        out[label] = {"days": len(daily), "total_pnl_usd_m": float(tot.sum() / 1e6), "edge_usd_m": float(edge.sum() / 1e6),
                      "inventory_pnl_usd_m": float(inv.sum() / 1e6), "daily_std_usd": float(tot.std()),
                      "sharpe_annual": float(tot.mean() / tot.std() * math.sqrt(252)),
                      "mean_vega_inventory_usd_per_vol_pt": float(vega.mean()), "std_vega_inventory": float(vega.std()),
                      "trades_per_day": float(np.mean([d["trades"] for d in daily])),
                      "worst_days": [{"date": int(dates[i]), "pnl_usd": float(tot[i])} for i in worst],
                      "max_drawdown_usd_m": float((np.maximum.accumulate(np.cumsum(tot)) - np.cumsum(tot)).max() / 1e6)}
        series[label] = np.cumsum(tot)
    return out, series


def main():
    summary = {}
    inv = simulate_avellaneda_stoikov("inventory", n_paths=1000, seed=5).stats()
    sym = simulate_avellaneda_stoikov("symmetric", n_paths=1000, seed=5).stats()
    summary["avellaneda_stoikov"] = {"inventory_strategy": inv, "symmetric_strategy": sym}
    rows = []
    for h in np.round(np.arange(0.05, 1.55, 0.05), 2):
        sim = simulate_informed_flow(float(h), seed=7)
        rows.append({"half_spread": float(h), **sim, "closed_form": informed_flow_expected_pnl(float(h), 1.0, 0.2, 0.5)})
    best = max(rows, key=lambda r: r["pnl_per_arrival"])
    summary["informed_flow"] = {"setup": "jump 1, 20% informed, noise traders accept a half-spread below an exponential(0.5) reservation",
                                "optimal_half_spread": best["half_spread"], "optimal_pnl_per_arrival": best["pnl_per_arrival"],
                                "break_even_half_spread_min": min(r["half_spread"] for r in rows if r["pnl_per_arrival"] > 0), "grid": rows}
    gm = glosten_milgrom_path(90.0, 110.0, True, 0.3, 40, seed=3)
    summary["glosten_milgrom"] = {"trades_to_spread_below_1": int(np.argmax(gm[:, 1] - gm[:, 0] < 1.0)),
                                  "first_quotes": gm[:5].round(2).tolist(), "after_20": gm[20].round(2).tolist()}
    pins = []
    for dist in (0.0, 0.002, 0.005, 0.01, 0.02):
        p, a = pin_risk(7000.0, 7000.0 * (1 + dist), 0.004, 0.012, seed=9)
        pins.append({"close_above_strike_pct": 100 * dist, "pnl_std_points": float(p.std()), "pnl_1pct_quantile": float(np.quantile(p, 0.01)),
                     "mean_contracts_assigned": float(a.mean())})
    summary["pin_risk_100_contracts_7000_strike"] = pins
    summary["spx_box_spread_rates"] = real_box_rates()
    dates, spot, vix = load_history()
    summary["option_market_maker_spx_2004_2026"], series = option_mm(dates, spot, vix)
    OUT.mkdir(exist_ok=True)
    (OUT / "e10_market_making.json").write_text(json.dumps(summary, indent=2, default=float))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot([r["half_spread"] for r in rows], [r["pnl_per_arrival"] for r in rows], "o", ms=3, label="simulation")
    ax[0].plot([r["half_spread"] for r in rows], [r["closed_form"] for r in rows], "-", label="closed form")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel("half-spread (in units of the informed jump)")
    ax[0].set_ylabel("expected P&L per arriving trader")
    ax[0].set_title("Quote width vs adverse selection (20% informed)")
    ax[0].legend()
    yrs = 2004 + np.arange(len(next(iter(series.values())))) / 252
    for label, s in series.items():
        ax[1].plot(yrs, s / 1e6, label=label, lw=1)
    ax[1].set_ylabel("cumulative P&L ($ million)")
    ax[1].set_title("Simulated SPX option market maker on real 2004-2026 moves")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e10_market_making.png", dpi=130)
    printable = {k: v for k, v in summary.items() if k != "informed_flow"}
    printable["informed_flow"] = {k: v for k, v in summary["informed_flow"].items() if k != "grid"}
    print(json.dumps(printable, indent=1, default=float))


if __name__ == "__main__":
    main()
