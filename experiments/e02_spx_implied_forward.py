import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.market.parity import implied_forward

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "spx_20261214_exp20270319.csv"
OUT = ROOT / "results"
SPOT = 6984.58
DAYS = 95
T = DAYS / 365.0
SOFR = 0.0391
ES_MAR27_CLOSE = 7076.5
ASSUMED_DIVIDEND_YIELDS = (0.010, 0.012, 0.014)


def load_pairs(path):
    quotes = {}
    for row in csv.DictReader(open(path)):
        bid, ask = float(row["bid"] or 0), float(row["ask"] or 0)
        if bid <= 0 or ask <= 0 or ask < bid:
            continue
        quotes.setdefault(float(row["strike"]), {})[row["kind"]] = (bid, ask, row["contract"])
    strikes, calls, puts, spreads, mixed = [], [], [], [], []
    for k in sorted(quotes):
        if "C" in quotes[k] and "P" in quotes[k]:
            (cb, ca, cn), (pb, pa, pn) = quotes[k]["C"], quotes[k]["P"]
            strikes.append(k)
            calls.append(0.5 * (cb + ca))
            puts.append(0.5 * (pb + pa))
            spreads.append(np.hypot(ca - cb, pa - pb))
            mixed.append(cn[:4] != pn[:4])
    return tuple(np.array(x) for x in (strikes, calls, puts, spreads, mixed))


def main():
    K, C, P, spread, mixed = load_pairs(RAW)
    fit = implied_forward(K, C, P, T, weights=1.0 / spread ** 2)
    per_strike = K + (C - P) / fit.discount
    pv_dividends = SPOT - fit.discount * fit.forward
    summary = {
        "pairs_quoted": int(K.size),
        "pairs_used": int(fit.used.sum()),
        "pairs_rejected": [float(k) for k in K[~fit.used]],
        "spot": SPOT,
        "expiry_years": T,
        "implied_forward": fit.forward,
        "spot_minus_forward": SPOT - fit.forward,
        "implied_discount_factor": fit.discount,
        "implied_rate": fit.rate,
        "sofr_reference": SOFR,
        "implied_rate_minus_sofr_bp": 1e4 * (fit.rate - SOFR),
        "carry_r_minus_q": fit.carry(SPOT),
        "dividend_yield_with_implied_rate": fit.dividend_yield(SPOT),
        "dividend_yield_with_sofr": fit.dividend_yield(SPOT, SOFR),
        "pv_dividends_index_points": pv_dividends,
        "es_mar27_close": ES_MAR27_CLOSE,
        "forward_minus_es": fit.forward - ES_MAR27_CLOSE,
        "spot_consistent_with_forward": {f"{q:.3f}": fit.forward * np.exp(-(fit.rate - q) * T)
                                          for q in ASSUMED_DIVIDEND_YIELDS},
        "median_abs_residual_used": float(np.median(np.abs(fit.residuals[fit.used]))),
        "median_bid_ask_of_c_minus_p": float(np.median(spread[fit.used])),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "e02_spx_implied_forward.json").write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True)
    axes[0].scatter(K[fit.used], per_strike[fit.used], s=10, label="used")
    axes[0].scatter(K[~fit.used], per_strike[~fit.used], s=25, marker="x", color="red", label="rejected")
    axes[0].axhline(fit.forward, color="black", lw=0.8, label=f"fitted forward {fit.forward:.1f}")
    axes[0].axhline(ES_MAR27_CLOSE, color="green", lw=0.8, ls=":", label=f"E-mini Mar 27 {ES_MAR27_CLOSE:.1f}")
    axes[0].set_ylim(fit.forward - 60, fit.forward + 60)
    axes[0].set_ylabel("K + (C − P) / DF")
    axes[0].set_title("SPX, 14 Dec 2026 close, expiry 19 Mar 2027")
    axes[0].legend(fontsize=8)
    axes[1].scatter(K[fit.used], fit.residuals[fit.used], s=10)
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylim(-5, 5)
    axes[1].set_ylabel("parity residual (index pts)")
    axes[1].set_xlabel("strike")
    fig.tight_layout()
    fig.savefig(OUT / "e02_spx_implied_forward.png", dpi=130)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
