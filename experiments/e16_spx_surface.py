import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.formulas.black import black_price, bsm_greeks
from edlab.market.chain import build_slice, forward_carry_between
from edlab.methods.fourier import cf_bates, cf_heston, cos_price
from edlab.vol.implied import implied_vol_black
from edlab.vol.ssvi import SSVI, fit_ssvi
from edlab.vol.svi import fit_svi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
SOFR = 0.0391
CHAINS = (("spx_20261214_exp20270115.csv", 32, "15 Jan 2027"), ("spx_20261214_exp20270319.csv", 95, "19 Mar 2027"),
          ("spx_20261214_exp20270617.csv", 185, "17 Jun 2027"), ("spx_20261214_exp20271217.csv", 368, "17 Dec 2027"))


def slices():
    out = []
    for name, days, label in CHAINS:
        s = build_slice(RAW / name, days / 365.0, "SPX2", min_moneyness=0.6, max_moneyness=1.3)
        out.append((label, s))
    return out


def weights(s):
    width = np.maximum(s.ask_vol - s.bid_vol, 0.002)
    return 1.0 / (2.0 * s.mid_vol * s.expiry * width) ** 2


def atm_skew(fun_w, T, h=0.01):
    w0 = fun_w(0.0)
    dw = (fun_w(h) - fun_w(-h)) / (2 * h)
    return dw / (2.0 * math.sqrt(w0 * T))


def term_structure(sl):
    rows = []
    for label, s in sl:
        rows.append({"expiry": label, "years": s.expiry, "forward": s.forward, "implied_rate": s.rate, "pairs_used": s.pairs_used,
                     "quotes": int(len(s.strikes)), "atm_vol": s.atm_vol(), "median_bid_ask_vol_pts": float(100 * np.median(s.ask_vol - s.bid_vol))})
    carries = []
    for (l1, a), (l2, b) in zip(sl[:-1], sl[1:]):
        carries.append({"from": l1, "to": l2, **forward_carry_between(a, b)})
    return rows, carries


def svi_slices(sl):
    out, fits = [], []
    kk = np.linspace(-1.5, 1.5, 3001)
    for label, s in sl:
        f = fit_svi(s.k, s.total_variance, weights=weights(s))
        err = 100 * (f.implied_vol(s.k, s.expiry) - s.mid_vol)
        inside = (f.implied_vol(s.k, s.expiry) >= s.bid_vol - 1e-4) & (f.implied_vol(s.k, s.expiry) <= s.ask_vol + 1e-4)
        g = f.durrleman_g(kk)
        out.append({"expiry": label, "rmse_vol_pts": float(np.sqrt(np.mean(err ** 2))), "inside_bid_ask": float(inside.mean()),
                    "min_g_on_wide_axis": float(g.min()), "butterfly_free_on_wide_axis": bool(g.min() >= 0),
                    "atm_skew": float(atm_skew(lambda x: float(f.total_variance(x)), s.expiry))})
        fits.append(f)
    calendar = []
    for (l1, a), f1, (l2, b), f2 in zip(sl[:-1], fits[:-1], sl[1:], fits[1:]):
        diff = f2.total_variance(kk) - f1.total_variance(kk)
        calendar.append({"between": f"{l1} / {l2}", "min_total_variance_increase": float(diff.min()), "calendar_free": bool(diff.min() >= 0),
                         "worst_k": float(kk[np.argmin(diff)])})
    return out, calendar, fits


def ssvi_surface(sl):
    thetas = np.array([s.atm_vol() ** 2 * s.expiry for _, s in sl])
    model = fit_ssvi([s.k for _, s in sl], [s.total_variance for _, s in sl], [weights(s) for _, s in sl], thetas)
    rows = []
    for (label, s), th in zip(sl, thetas):
        v = model.implied_vol(s.k, th, s.expiry)
        err = 100 * (v - s.mid_vol)
        inside = (v >= s.bid_vol - 1e-4) & (v <= s.ask_vol + 1e-4)
        rows.append({"expiry": label, "theta": float(th), "rmse_vol_pts": float(np.sqrt(np.mean(err ** 2))), "inside_bid_ask": float(inside.mean()),
                     "atm_skew": float(atm_skew(lambda x: float(model.total_variance(x, th)), s.expiry))})
    a, b = model.butterfly_conditions(thetas)
    return model, thetas, {"params": {"rho": model.rho, "eta": model.eta, "gamma": model.gamma},
                           "butterfly_free": model.is_butterfly_free(thetas), "calendar_free": model.is_calendar_free(thetas),
                           "max_theta_phi_1_plus_rho": float(a.max()), "max_theta_phi2_1_plus_rho": float(b.max()), "slices": rows}


def skew_power_law(svi_rows, sl):
    T = np.array([s.expiry for _, s in sl])
    sk = np.abs(np.array([r["atm_skew"] for r in svi_rows]))
    slope, intercept = np.polyfit(np.log(T), np.log(sk), 1)
    return {"maturities": T.tolist(), "abs_atm_skew": sk.tolist(), "power_law_exponent": float(slope),
            "implied_hurst_if_rough": float(0.5 + slope), "skew_at_1y": float(math.exp(intercept))}


def joint_calibration(sl, name):
    data = []
    for _, s in sl:
        put = s.kinds == "P"
        target = np.where(put, black_price(s.forward, s.strikes, s.expiry, s.mid_vol, s.discount, "put"),
                          black_price(s.forward, s.strikes, s.expiry, s.mid_vol, s.discount, "call"))
        vega = np.array([bsm_greeks(s.forward * s.discount, k, s.expiry, 0.0, v)["vega"] for k, v in zip(s.strikes, s.mid_vol)])
        width = np.maximum(s.ask_vol - s.bid_vol, 0.002)
        data.append((s, put, target, vega, 1.0 / width))
    if name == "Heston":
        make = lambda p, T: cf_heston(*p, T)
        x0, lo, hi = [2.0, 0.04, 1.0, -0.7, 0.04], [0.05, 0.001, 0.05, -0.999, 0.001], [20.0, 0.5, 5.0, 0.5, 0.5]
        names = ["kappa", "theta", "xi", "rho", "v0"]
    else:
        make = lambda p, T: cf_bates(*p, T)
        x0, lo, hi = [2.0, 0.04, 1.0, -0.7, 0.04, 0.5, -0.1, 0.1], [0.05, 0.001, 0.05, -0.999, 0.001, 0.0, -0.6, 0.01], [20.0, 0.5, 5.0, 0.5, 0.5, 5.0, 0.3, 0.5]
        names = ["kappa", "theta", "xi", "rho", "v0", "lambda", "mu_j", "sigma_j"]

    def resid(p):
        out = []
        for s, put, target, vega, w in data:
            c = cos_price(make(p, s.expiry), s.forward, s.strikes, s.expiry, s.discount, N=256)
            model = np.where(put, c - s.discount * (s.forward - s.strikes), c)
            r = (model - target) / vega * w
            out.append(np.where(np.isfinite(r), r, 1e3))
        return np.concatenate(out)

    t0 = time.perf_counter()
    rng = np.random.default_rng(1)
    starts = [np.array(x0)] + [np.array(lo) + (np.array(hi) - np.array(lo)) * rng.random(len(lo)) for _ in range(3)]
    best = min((least_squares(resid, s0, bounds=(lo, hi), x_scale="jac", max_nfev=300) for s0 in starts), key=lambda r: r.cost)
    el = time.perf_counter() - t0
    rows = []
    for (label, s), (_, put, _, _, _) in zip(sl, data):
        c = cos_price(make(best.x, s.expiry), s.forward, s.strikes, s.expiry, s.discount, N=512)
        prices = np.where(put, c - s.discount * (s.forward - s.strikes), c)
        vols = np.array([implied_vol_black(x, s.forward, k, s.expiry, s.discount, "put" if p else "call") for x, k, p in zip(prices, s.strikes, put)])
        err = 100 * (vols - s.mid_vol)
        rows.append({"expiry": label, "rmse_vol_pts": float(np.sqrt(np.nanmean(err ** 2))), "inside_bid_ask": float(np.mean((vols >= s.bid_vol - 1e-4) & (vols <= s.ask_vol + 1e-4)))})
    p = dict(zip(names, map(float, best.x)))
    p["feller_ratio"] = 2 * p["kappa"] * p["theta"] / p["xi"] ** 2
    return {"params": p, "seconds": el, "slices": rows}


def main():
    sl = slices()
    ts, carries = term_structure(sl)
    svi_rows, calendar, fits = svi_slices(sl)
    model, thetas, ssvi_res = ssvi_surface(sl)
    summary = {"term_structure": ts, "spot_free_forward_carry": carries, "svi_per_slice": svi_rows, "svi_calendar_checks": calendar,
               "ssvi": ssvi_res, "atm_skew_term_structure_svi": skew_power_law(svi_rows, sl)}
    for name in ("Heston", "Bates"):
        summary[f"{name.lower()}_joint_calibration"] = joint_calibration(sl, name)
        print(name, json.dumps(summary[f"{name.lower()}_joint_calibration"]), flush=True)
    (OUT / "e16_spx_surface.json").write_text(json.dumps(summary, indent=2, default=float))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for (label, s), f, th in zip(sl, fits, thetas):
        line, = ax[0].plot(s.k, 100 * s.mid_vol, ".", ms=2)
        kk = np.linspace(s.k.min(), s.k.max(), 200)
        ax[0].plot(kk, 100 * model.implied_vol(kk, th, s.expiry), "-", color=line.get_color(), lw=1, label=f"{label} (SSVI)")
    ax[0].set_xlabel("log-moneyness ln(K/F)")
    ax[0].set_ylabel("implied vol (%)")
    ax[0].set_title("SPX surface, 14 Dec 2026: quotes and one SSVI")
    ax[0].legend(fontsize=7)
    sk = summary["atm_skew_term_structure_svi"]
    ax[1].loglog(sk["maturities"], sk["abs_atm_skew"], "o", label="ATM skew |dσ/dk| (SVI per slice)")
    tt = np.linspace(0.05, 1.2, 50)
    ax[1].loglog(tt, sk["skew_at_1y"] * tt ** sk["power_law_exponent"], "-", label=f"power law T^{sk['power_law_exponent']:.2f}")
    ax[1].set_xlabel("maturity (years)")
    ax[1].set_title("ATM skew term structure")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e16_spx_surface.png", dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if "joint" not in k}, indent=1, default=float))


if __name__ == "__main__":
    main()
