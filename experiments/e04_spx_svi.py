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
from e03_spx_smile import otm_quotes

from edlab.market.parity import implied_forward
from edlab.vol.implied import implied_vol_black
from edlab.vol.svi import fit_svi

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    K, C, P, spread, _ = load_pairs(RAW)
    fit = implied_forward(K, C, P, T, weights=1.0 / spread ** 2)
    F, DF = fit.forward, fit.discount
    rows = otm_quotes(RAW, F)
    strikes = np.array([r[0] for r in rows])
    bid = np.array([implied_vol_black(r[2], F, r[0], T, DF, r[1]) for r in rows])
    ask = np.array([implied_vol_black(r[3], F, r[0], T, DF, r[1]) for r in rows])
    mid = np.array([implied_vol_black(0.5 * (r[2] + r[3]), F, r[0], T, DF, r[1]) for r in rows])
    valid = np.isfinite(bid) & np.isfinite(ask) & np.isfinite(mid)
    ranges = {}
    fits = {}
    for lo, hi in ((0.9, 1.07), (0.8, 1.1), (0.7, 1.15), (0.5, 1.3)):
        sel = valid & (strikes / F > lo) & (strikes / F < hi)
        kk = np.log(strikes[sel] / F)
        width = np.maximum(ask[sel] - bid[sel], 0.002)
        f_ = fit_svi(kk, mid[sel] ** 2 * T, weights=1.0 / (2.0 * mid[sel] * T * width) ** 2)
        v_ = f_.implied_vol(kk, T)
        ranges[f"{lo:.2f}-{hi:.2f}"] = {
            "quotes": int(sel.sum()),
            "rmse_vol_pts": float(100 * np.sqrt(np.mean((v_ - mid[sel]) ** 2))),
            "share_inside_bid_ask": float(np.mean((v_ >= bid[sel]) & (v_ <= ask[sel]))),
            "min_durrleman_g": float(f_.durrleman_g(np.linspace(-1.2, 0.5, 4001)).min()),
        }
        fits[(lo, hi)] = (f_, sel)
    svi, ok = fits[(0.5, 1.3)]
    k = np.log(strikes[ok] / F)
    model = svi.implied_vol(k, T)
    err = model - mid[ok]
    inside = (model >= bid[ok]) & (model <= ask[ok])
    grid = np.linspace(-1.2, 0.5, 4001)
    g = svi.durrleman_g(grid)
    dens = svi.density(grid)
    atm_w = svi.total_variance(0.0)
    logn = norm.pdf((grid + 0.5 * atm_w) / np.sqrt(atm_w)) / np.sqrt(atm_w)

    def prob_below(level):
        kk = np.log(level / F)
        mask = grid <= kk
        trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
        return float(trap(dens[mask], grid[mask])), float(norm.cdf((kk + 0.5 * atm_w) / np.sqrt(atm_w)))

    probs = {f"{int(100 * x)}%": dict(zip(("svi", "lognormal_atm_vol"), prob_below(x * F))) for x in (0.7, 0.8, 0.9, 1.1, 1.2)}
    left, right = svi.wing_slopes()
    summary = {
        "fit_quality_by_strike_range": ranges,
        "params": {"a": svi.a, "b": svi.b, "rho": svi.rho, "m": svi.m, "sigma": svi.sigma},
        "quotes_fitted": int(ok.sum()),
        "rmse_vol_pts": float(100 * np.sqrt(np.mean(err ** 2))),
        "max_abs_error_vol_pts": float(100 * np.max(np.abs(err))),
        "share_inside_bid_ask": float(inside.mean()),
        "atm_vol": float(np.sqrt(atm_w / T)),
        "min_durrleman_g": float(g.min()),
        "butterfly_arbitrage_free": bool(g.min() >= 0),
        "min_total_variance": float(svi.min_variance()),
        "wing_slopes_left_right": [left, right],
        "lee_bound_ok": bool(max(left, right) <= 2.0),
        "prob_below_or_above_level": probs,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "e04_spx_svi.json").write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    m = strikes[ok] / F
    axes[0].fill_between(m, 100 * bid[ok], 100 * ask[ok], alpha=0.3, label="market bid-ask")
    axes[0].plot(m, 100 * model, color="black", lw=1, label="SVI fit")
    axes[0].set_xlabel("strike / forward")
    axes[0].set_ylabel("implied vol (%)")
    axes[0].set_title(f"SVI fit, RMSE {summary['rmse_vol_pts']:.2f} vol pts")
    axes[0].legend(fontsize=8)
    level = F * np.exp(grid)
    axes[1].plot(level, dens / level, label="SVI risk-neutral density")
    axes[1].plot(level, logn / level, ls="--", label="lognormal at ATM vol")
    axes[1].set_xlim(0.55 * F, 1.3 * F)
    axes[1].set_xlabel("S&P 500 level on 19 Mar 2027")
    axes[1].set_title("Risk-neutral density")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e04_spx_svi.png", dpi=130)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
