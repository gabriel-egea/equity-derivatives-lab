import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e02_spx_implied_forward import RAW, T, load_pairs

from edlab.formulas.black import black_d1_d2
from edlab.market.parity import implied_forward
from edlab.vol.implied import implied_vol_black

OUT = Path(__file__).resolve().parents[1] / "results"


def otm_quotes(path, forward):
    rows = []
    for row in csv.DictReader(open(path)):
        bid, ask, K = float(row["bid"] or 0), float(row["ask"] or 0), float(row["strike"])
        kind = "put" if K < forward else "call"
        if row["kind"] != ("P" if kind == "put" else "C") or bid <= 0 or ask <= bid:
            continue
        yahoo_iv = float(row["iv"].rstrip("%").replace(",", "")) / 100 if row["iv"].endswith("%") else float("nan")
        rows.append((K, kind, bid, ask, yahoo_iv))
    return sorted(rows)


def interp_vol(k_target, strikes, vols):
    return float(np.interp(k_target, strikes, vols))


def main():
    K, C, P, spread, _ = load_pairs(RAW)
    fit = implied_forward(K, C, P, T, weights=1.0 / spread ** 2)
    F, DF = fit.forward, fit.discount
    rows = otm_quotes(RAW, F)
    strikes = np.array([r[0] for r in rows])
    iv = {}
    for name, idx in (("bid", 2), ("ask", 3)):
        iv[name] = np.array([implied_vol_black(r[idx], F, r[0], T, DF, r[1]) for r in rows])
    iv["mid"] = np.array([implied_vol_black(0.5 * (r[2] + r[3]), F, r[0], T, DF, r[1]) for r in rows])
    yahoo = np.array([r[4] for r in rows])
    ok = np.isfinite(iv["mid"]) & np.isfinite(iv["bid"]) & np.isfinite(iv["ask"])
    smile_k, smile_v = strikes[ok], iv["mid"][ok]
    order = np.argsort(smile_k)
    smile_k, smile_v = smile_k[order], smile_v[order]
    atm = interp_vol(F, smile_k, smile_v)
    d1, _ = black_d1_d2(F, smile_k, T, smile_v)
    call_delta = norm.cdf(d1)
    lower, upper = smile_k < F, smile_k > F
    k25p = float(np.interp(-0.25, (call_delta[lower] - 1.0)[::-1], smile_k[lower][::-1]))
    k25c = float(np.interp(0.25, call_delta[upper][::-1], smile_k[upper][::-1]))
    v25p, v25c = interp_vol(k25p, smile_k, smile_v), interp_vol(k25c, smile_k, smile_v)
    v90, v110 = interp_vol(0.9 * F, smile_k, smile_v), interp_vol(1.1 * F, smile_k, smile_v)
    both = ok & np.isfinite(yahoo) & (yahoo > 0)
    summary = {
        "forward": F,
        "otm_quotes": int(len(rows)),
        "invertible_bid_and_ask": int(ok.sum()),
        "atm_forward_vol": atm,
        "vol_90pct_forward": v90,
        "vol_110pct_forward": v110,
        "skew_90_110_vol_pts": 100 * (v90 - v110),
        "strike_25d_put": k25p,
        "strike_25d_call": k25c,
        "vol_25d_put": v25p,
        "vol_25d_call": v25c,
        "risk_reversal_25d_vol_pts": 100 * (v25c - v25p),
        "butterfly_25d_vol_pts": 100 * (0.5 * (v25c + v25p) - atm),
        "median_bid_ask_width_vol_pts_within_10pct": float(100 * np.median((iv["ask"] - iv["bid"])[ok & (abs(strikes / F - 1) < 0.1)])),
        "yahoo_minus_ours_median_vol_pts_puts": float(100 * np.median((yahoo - iv["mid"])[both & (strikes < F)])),
        "yahoo_minus_ours_median_vol_pts_calls": float(100 * np.median((yahoo - iv["mid"])[both & (strikes > F)])),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "e03_spx_smile.json").write_text(json.dumps(summary, indent=2))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    m = strikes / F
    ax.fill_between(m[ok][order], 100 * iv["bid"][ok][order], 100 * iv["ask"][ok][order], alpha=0.3, label="bid-ask")
    ax.plot(m[ok][order], 100 * smile_v, lw=1, label="mid")
    ax.scatter(m[both], 100 * yahoo[both], s=6, color="red", label="Yahoo displayed IV")
    ax.axvline(1.0, color="grey", lw=0.6, ls=":")
    ax.set_xlim(0.6, 1.2)
    ax.set_ylim(5, 45)
    ax.set_xlabel("strike / forward")
    ax.set_ylabel("Black implied vol (%)")
    ax.set_title("SPX smile, 14 Dec 2026, expiry 19 Mar 2027 (OTM options)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e03_spx_smile.png", dpi=130)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
