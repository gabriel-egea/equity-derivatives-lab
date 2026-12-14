import json
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e02_spx_implied_forward import RAW, T, load_pairs
from e03_spx_smile import otm_quotes

from edlab.formulas.black import black_price
from edlab.market.parity import implied_forward
from edlab.methods.fourier import (cf_bates, cf_cgmy, cf_heston, cf_merton, cf_nig, cf_variance_gamma, cos_price, fft_price,
                                   lewis_price)
from edlab.vol.implied import implied_vol_black

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "results"

MODELS = {
    "Heston": (lambda p: cf_heston(*p, T), ["kappa", "theta", "xi", "rho", "v0"],
               [2.0, 0.04, 1.0, -0.7, 0.03], ([0.05, 0.001, 0.05, -0.999, 0.001], [20.0, 0.5, 5.0, 0.5, 0.5])),
    "Bates": (lambda p: cf_bates(*p, T), ["kappa", "theta", "xi", "rho", "v0", "lambda", "mu_j", "sigma_j"],
              [2.0, 0.04, 1.0, -0.7, 0.03, 0.3, -0.1, 0.1], ([0.05, 0.001, 0.05, -0.999, 0.001, 0.0, -0.6, 0.01], [20.0, 0.5, 5.0, 0.5, 0.5, 5.0, 0.3, 0.5])),
    "Merton": (lambda p: cf_merton(*p, T), ["sigma", "lambda", "mu_j", "sigma_j"],
               [0.12, 0.5, -0.1, 0.1], ([0.01, 0.0, -0.6, 0.01], [0.6, 10.0, 0.3, 0.6])),
    "Variance Gamma": (lambda p: cf_variance_gamma(*p, T), ["sigma", "nu", "theta"],
                       [0.15, 0.3, -0.2], ([0.01, 0.005, -1.5], [0.8, 3.0, 0.5])),
    "NIG": (lambda p: cf_nig(p[0], p[0] * p[1], p[2], T), ["alpha", "beta_over_alpha", "delta"],
            [10.0, -0.5, 0.3], ([0.5, -0.99, 0.01], [100.0, 0.99, 3.0])),
    "CGMY": (lambda p: cf_cgmy(*p, T), ["C", "G", "M", "Y"],
             [0.5, 5.0, 10.0, 0.5], ([0.001, 0.1, 1.0, -1.0], [20.0, 50.0, 100.0, 1.6])),
}


def market():
    K, C, P, spread, _ = load_pairs(RAW)
    fit = implied_forward(K, C, P, T, weights=1.0 / spread ** 2)
    F, DF = fit.forward, fit.discount
    rows = otm_quotes(RAW, F)
    strikes = np.array([r[0] for r in rows])
    bid = np.array([implied_vol_black(r[2], F, r[0], T, DF, r[1]) for r in rows])
    ask = np.array([implied_vol_black(r[3], F, r[0], T, DF, r[1]) for r in rows])
    mid = np.array([implied_vol_black(0.5 * (r[2] + r[3]), F, r[0], T, DF, r[1]) for r in rows])
    sel = np.isfinite(bid) & np.isfinite(ask) & np.isfinite(mid) & (strikes / F > 0.6) & (strikes / F < 1.15)
    return F, DF, strikes[sel], bid[sel], ask[sel], mid[sel]


def model_vols(phi, F, DF, K):
    otm_put = K < F
    c = cos_price(phi, F, K, T, DF, N=512)
    p = c - DF * (F - K)
    prices = np.where(otm_put, p, c)
    return np.array([implied_vol_black(x, F, k, T, DF, "put" if put else "call") for x, k, put in zip(prices, K, otm_put)])


def calibrate(name, F, DF, K, mid, width):
    make, names, x0, bounds = MODELS[name]
    from edlab.formulas.black import bsm_greeks
    vega = np.array([bsm_greeks(F * DF, k, T, 0.0, v, 0.0)["vega"] for k, v in zip(K, mid)]) * DF / DF
    otm_put = K < F
    target = np.where(otm_put, black_price(F, K, T, mid, DF, "put"), black_price(F, K, T, mid, DF, "call"))
    w = 1.0 / np.maximum(width, 0.002)

    def resid(p):
        try:
            c = cos_price(make(p), F, K, T, DF, N=256)
        except (FloatingPointError, ValueError, ZeroDivisionError):
            return np.full(len(K), 1e3)
        model = np.where(otm_put, c - DF * (F - K), c)
        r = (model - target) / vega * w
        return np.where(np.isfinite(r), r, 1e3)

    best = None
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    lo, hi = np.array(bounds[0]), np.array(bounds[1])
    starts = [np.array(x0)] + [lo + (hi - lo) * rng.random(len(lo)) for _ in range(5)]
    for s in starts:
        res = least_squares(resid, s, bounds=bounds, x_scale="jac", max_nfev=400)
        if best is None or res.cost < best.cost:
            best = res
    elapsed = time.perf_counter() - t0
    vols = model_vols(make(best.x), F, DF, K)
    return best.x, vols, elapsed


def speed(F, DF):
    phi = cf_heston(2.0, 0.04, 1.0, -0.7, 0.03, T)
    K = np.linspace(0.6, 1.3, 300) * F
    out = {}
    for label, fn in (("cos_N128", lambda: cos_price(phi, F, K, T, DF, N=128)), ("cos_N512", lambda: cos_price(phi, F, K, T, DF, N=512)),
                      ("fft_4096", lambda: fft_price(phi, F, K, T, DF)), ("lewis_quad", lambda: lewis_price(phi, F, K[::10], T, DF))):
        fn()
        t0 = time.perf_counter()
        for _ in range(5):
            v = fn()
        ms = (time.perf_counter() - t0) / 5 * 1000
        out[label] = {"ms": ms if label != "lewis_quad" else ms * 10, "strikes": 300}
    ref = lewis_price(phi, F, K[::30], T, DF)
    for N in (32, 64, 128, 256):
        out[f"cos_N{N}_max_error_vs_lewis"] = float(np.max(np.abs(cos_price(phi, F, K[::30], T, DF, N=N) - ref)))
    out["fft_max_error_vs_lewis"] = float(np.max(np.abs(fft_price(phi, F, K[::30], T, DF) - ref)))
    return out


def main():
    F, DF, K, bid, ask, mid = market()
    width = ask - bid
    results = {"forward": F, "quotes": int(len(K)), "strike_range": [float(K.min() / F), float(K.max() / F)], "models": {}}
    curves = {}
    for name in MODELS:
        params, vols, elapsed = calibrate(name, F, DF, K, mid, width)
        err = 100 * (vols - mid)
        inside = (vols >= bid - 1e-4) & (vols <= ask + 1e-4)
        atm = np.abs(np.log(K / F)) < 0.05
        wing = K / F < 0.85
        results["models"][name] = {"params": dict(zip(MODELS[name][1], map(float, params))), "rmse_vol_pts": float(np.sqrt(np.nanmean(err ** 2))),
                                   "rmse_core_95_105": float(np.sqrt(np.nanmean(err[atm] ** 2))), "rmse_left_wing_below_85": float(np.sqrt(np.nanmean(err[wing] ** 2))),
                                   "max_abs_error": float(np.nanmax(np.abs(err))), "share_inside_bid_ask": float(np.mean(inside)), "calibration_seconds": elapsed}
        curves[name] = vols
        print(name, json.dumps(results["models"][name]), flush=True)
    results["speed_heston_full_strip"] = speed(F, DF)
    (OUT / "e13_fourier_models.json").write_text(json.dumps(results, indent=2, default=float))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    x = K / F
    ax[0].fill_between(x, 100 * bid, 100 * ask, color="0.85", label="market bid-ask")
    for name, v in curves.items():
        ax[0].plot(x, 100 * v, lw=1, label=name)
    ax[0].set_xlabel("strike / forward")
    ax[0].set_ylabel("implied vol (%)")
    ax[0].set_title("SPX 19 Mar 2027: one-expiry calibration")
    ax[0].legend(fontsize=7)
    for name, v in curves.items():
        ax[1].plot(x, 100 * (v - mid), lw=1, label=name)
    ax[1].fill_between(x, 100 * (bid - mid), 100 * (ask - mid), color="0.85")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylim(-3, 3)
    ax[1].set_xlabel("strike / forward")
    ax[1].set_ylabel("model minus mid (vol pts)")
    ax[1].set_title("Residuals (grey: bid-ask)")
    fig.tight_layout()
    fig.savefig(OUT / "e13_fourier_models.png", dpi=130)
    print(json.dumps(results["speed_heston_full_strip"], indent=1))


if __name__ == "__main__":
    main()
