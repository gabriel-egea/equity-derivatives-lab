import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.risk.book import Book, var_es
from edlab.vol.svi import SVI

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
RAW = ROOT / "data" / "raw"
MULT = 100.0
STRESS_DAYS = {20081015: "15 Oct 2008", 20081013: "13 Oct 2008 (rally)", 20150824: "24 Aug 2015", 20180205: "5 Feb 2018 (Volmageddon)",
               20200316: "16 Mar 2020", 20200312: "12 Mar 2020", 20220913: "13 Sep 2022 (CPI)", 20261210: "10 Dec 2026"}


def build_book():
    e02 = json.loads((OUT / "e02_spx_implied_forward.json").read_text())
    svi = SVI(**json.loads((OUT / "e04_spx_svi.json").read_text())["params"])
    F, T, r, q = e02["implied_forward"], e02["expiry_years"], e02["implied_rate"], 0.012
    S = F * math.exp(-(r - q) * T)
    book = Book(S, r, q)
    legs = [(0.90, "put", -400), (0.95, "put", -200), (1.00, "call", -100), (1.00, "put", -100), (1.05, "call", 300)]
    for m, kind, qty in legs:
        book.add(round(m * F / 5) * 5, T, kind, qty, float(svi.implied_vol(math.log(m), T)))
    return book.delta_hedge(), legs


def load_history():
    spx = np.genfromtxt(RAW / "spx_daily_ohlc.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vix = np.genfromtxt(RAW / "vix_daily.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vmap = dict(zip(vix["date"], vix["close"]))
    dates = spx["date"][1:]
    ret = np.diff(spx["close"]) / spx["close"][:-1]
    v_prev = np.array([vmap.get(d, np.nan) for d in spx["date"][:-1]])
    v_now = np.array([vmap.get(d, np.nan) for d in dates])
    dv = (v_now - v_prev) / 100.0
    ok = np.isfinite(dv)
    return dates[ok], ret[ok], dv[ok]


def main():
    book, legs = build_book()
    cash = {k: MULT * v for k, v in book.cash_greeks().items()}
    spot_moves = np.array([-0.2, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1])
    vol_moves = np.array([-0.05, 0.0, 0.05, 0.1, 0.2, 0.3])
    grid = MULT * book.scenario_grid(spot_moves, vol_moves, time_shift=1 / 252)

    dates, ret, dv = load_history()
    stress = {}
    for d, label in STRESS_DAYS.items():
        i = np.where(dates == d)[0]
        if i.size == 0:
            continue
        i = int(i[0])
        terms = book.pnl_explain(book.spot * (1 + ret[i]), dv[i], 1 / 252)
        stress[label] = {"spx_return_pct": 100 * ret[i], "vix_change_pts": 100 * dv[i],
                         "full_revaluation": MULT * terms["actual"],
                         "delta_gamma": MULT * (terms["delta"] + terms["gamma"] + terms["theta"]),
                         "delta_gamma_vega": MULT * (terms["delta"] + terms["gamma"] + terms["theta"] + terms["vega"]),
                         "explain": {k: MULT * v for k, v in terms.items() if k not in ("actual",)}}

    sel = dates >= 20080101
    pnl = {m: MULT * book.historical_pnl(ret[sel], dv[sel], method=m) for m in ("full", "delta_gamma", "delta_gamma_vega")}
    risk = {}
    for m, p in pnl.items():
        v99, es99 = var_es(p, 0.99)
        v975, es975 = var_es(p, 0.975)
        risk[m] = {"VaR99": v99, "ES99": es99, "ES97.5": es975, "mean_daily": float(p.mean()),
                   "share_of_days_positive": float((p > 0).mean())}
    err = pnl["delta_gamma_vega"] - pnl["full"]
    summary = {"book_legs": [{"strike_over_forward": m, "kind": k, "contracts": q} for m, k, q in legs],
               "spot": book.spot, "stock_hedge_units": book.stock, "cash_greeks_usd": cash,
               "scenario_grid_usd": {"spot_moves": spot_moves.tolist(), "vol_moves_pts": (100 * vol_moves).tolist(), "pnl": grid.tolist()},
               "stress_replays_usd": stress, "historical_one_day_risk_2008_2026_usd": risk,
               "approximation_error_delta_gamma_vega_usd": {"mean_abs": float(np.mean(np.abs(err))), "worst": float(err[np.argmax(np.abs(err))])}}
    OUT.mkdir(exist_ok=True)
    (OUT / "e08_spx_book_risk.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    im = ax.imshow(grid / 1e6, cmap="RdYlGn", aspect="auto", origin="lower",
                   vmin=-np.abs(grid).max() / 1e6, vmax=np.abs(grid).max() / 1e6)
    ax.set_yticks(range(len(spot_moves)), [f"{100 * s:+.0f}%" for s in spot_moves])
    ax.set_xticks(range(len(vol_moves)), [f"{100 * v:+.0f}" for v in vol_moves])
    ax.set_ylabel("S&P 500 move")
    ax.set_xlabel("implied vol shift (vol points)")
    for a in range(len(spot_moves)):
        for b in range(len(vol_moves)):
            ax.text(b, a, f"{grid[a, b] / 1e6:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="P&L ($ million)")
    ax.set_title("Delta-hedged short-vol SPX book, one-day scenario P&L")
    fig.tight_layout()
    fig.savefig(OUT / "e08_spx_book_risk.png", dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if k != "scenario_grid_usd"}, indent=1))


if __name__ == "__main__":
    main()
