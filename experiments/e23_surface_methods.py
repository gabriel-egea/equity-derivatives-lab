import datetime as dt
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.formulas.black import black_price
from edlab.market.calendar import VarianceClock
from edlab.market.chain import build_slice, read_quotes
from edlab.vol.sabr import fit_sabr, hagan_lognormal, obloj, sabr_density
from edlab.vol.smile_methods import delta_polynomial_vol, fit_delta_polynomial, forward_delta, vanna_volga
from edlab.vol.smoothing import arbitrage_free_calls, arbitrage_violations, fit_svi_arbitrage_free
from edlab.vol.ssvi import fit_ssvi
from edlab.vol.surface_methods import fit_essvi, interpolate_total_variance, lee_max_moment_from_slope
from edlab.vol.svi import fit_svi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
FIG = ROOT / "results"
TODAY = dt.date(2026, 12, 14)
CHAINS = (("spx_20261214_exp20270115.csv", dt.date(2027, 1, 15), "15 Jan 2027"), ("spx_20261214_exp20270319.csv", dt.date(2027, 3, 19), "19 Mar 2027"),
          ("spx_20261214_exp20270617.csv", dt.date(2027, 6, 17), "17 Jun 2027"), ("spx_20261214_exp20271217.csv", dt.date(2027, 12, 17), "17 Dec 2027"))


def slices():
    out = []
    for name, exp, label in CHAINS:
        s = build_slice(RAW / name, (exp - TODAY).days / 365.0, "SPX2", min_moneyness=0.6, max_moneyness=1.3)
        out.append((label, name, exp, s))
    return out


def weights(s):
    width = np.maximum(s.ask_vol - s.bid_vol, 0.002)
    return 1.0 / (2.0 * s.mid_vol * s.expiry * width) ** 2


def stats(v, s):
    err = 100 * (v - s.mid_vol)
    inside = (v >= s.bid_vol - 1e-4) & (v <= s.ask_vol + 1e-4)
    return {"rmse_vol_pts": float(np.sqrt(np.nanmean(err ** 2))), "max_abs_err_vol_pts": float(np.nanmax(np.abs(err))), "inside_bid_ask": float(np.mean(inside))}


def smile_fits(sl):
    rows, keep = [], {}
    for label, _, _, s in sl:
        w = weights(s)
        svi = fit_svi(s.k, s.total_variance, weights=w)
        vw = 1.0 / np.maximum(s.ask_vol - s.bid_vol, 0.002) ** 2
        t0 = time.perf_counter()
        sab = fit_sabr(s.forward, s.strikes, s.expiry, s.mid_vol, beta=1.0, weights=vw)
        t_sabr = time.perf_counter() - t0
        v_ob = obloj(s.forward, s.strikes, s.expiry, sab["alpha"], 1.0, sab["rho"], sab["nu"])
        v_ha = hagan_lognormal(s.forward, s.strikes, s.expiry, sab["alpha"], 1.0, sab["rho"], sab["nu"])
        sab_h = fit_sabr(s.forward, s.strikes, s.expiry, s.mid_vol, beta=0.5, weights=vw, formula=hagan_lognormal)
        sab_o5 = fit_sabr(s.forward, s.strikes, s.expiry, s.mid_vol, beta=0.5, weights=vw, formula=obloj)
        v_h5 = hagan_lognormal(s.forward, s.strikes, s.expiry, sab_o5["alpha"], 0.5, sab_o5["rho"], sab_o5["nu"])
        v_o5 = obloj(s.forward, s.strikes, s.expiry, sab_o5["alpha"], 0.5, sab_o5["rho"], sab_o5["nu"])
        dlt = forward_delta(s.forward, s.strikes, s.expiry, s.mid_vol)
        pill = []
        for target in (-0.25, 0.5, 0.25):
            if target == 0.5:
                kk = s.forward
            else:
                d = dlt if target > 0 else dlt - 1.0
                kk = float(np.interp(target, d[::-1], s.strikes[::-1]))
            pill.append((kk, float(np.interp(kk, s.strikes, s.mid_vol))))
        pill = sorted(pill)
        v_vv = vanna_volga(s.forward, s.expiry, tuple(pill), s.strikes, df=s.discount)
        inner = (s.strikes >= pill[0][0]) & (s.strikes <= pill[2][0])
        coef = fit_delta_polynomial(s.forward, s.strikes, s.expiry, s.mid_vol, degree=4, weights=vw)
        v_dp = delta_polynomial_vol(s.forward, s.strikes, s.expiry, coef)
        dens = sabr_density(s.forward, np.linspace(0.4 * s.forward, 1.6 * s.forward, 2401), s.expiry, sab)
        rows.append({"expiry": label, "svi": stats(svi.implied_vol(s.k, s.expiry), s),
                     "sabr_obloj_beta1": {**stats(v_ob, s), "params": sab, "fit_seconds": t_sabr,
                                          "min_density_0p4_1p6F": float(dens.min())},
                     "beta1_hagan_minus_obloj_max_vol_pts": float(100 * np.max(np.abs(v_ha - v_ob))),
                     "sabr_obloj_beta05": {**stats(v_o5, s), "params": sab_o5},
                     "sabr_hagan_beta05": {**stats(hagan_lognormal(s.forward, s.strikes, s.expiry, sab_h["alpha"], 0.5, sab_h["rho"], sab_h["nu"]), s), "params": sab_h},
                     "beta05_hagan_minus_obloj_same_params_max_vol_pts": float(100 * np.max(np.abs(v_h5 - v_o5))),
                     "beta05_worst_strike": float(s.strikes[np.argmax(np.abs(v_h5 - v_o5))]),
                     "vanna_volga": {"pillars": [{"strike": float(k), "vol": float(v)} for k, v in pill], **stats(v_vv, s),
                                     "inside_pillars": stats(v_vv[inner], type("S", (), {"mid_vol": s.mid_vol[inner], "bid_vol": s.bid_vol[inner], "ask_vol": s.ask_vol[inner]})),
                                     "deep_put_wing_error_vol_pts": float(100 * (v_vv[0] - s.mid_vol[0])), "deep_put_strike": float(s.strikes[0])},
                     "delta_polynomial_deg4": stats(v_dp, s)})
        keep[label] = {"svi": svi, "sabr": sab, "vv": v_vv, "dp": v_dp, "ob": v_ob, "pill": pill}
    return rows, keep


def surfaces(sl):
    thetas = np.array([s.atm_vol() ** 2 * s.expiry for *_, s in sl])
    ks = [s.k for *_, s in sl]
    ws = [s.total_variance for *_, s in sl]
    wt = [weights(s) for *_, s in sl]
    ssvi = fit_ssvi(ks, ws, wt, thetas)
    ess = fit_essvi(ks, ws, wt, thetas)
    rows = []
    for (label, *_, s), th in zip(sl, thetas):
        v1 = np.sqrt(ssvi.total_variance(s.k, th) / s.expiry)
        v2 = np.sqrt(ess.total_variance(s.k, th) / s.expiry)
        rows.append({"expiry": label, "theta": float(th), "ssvi": stats(v1, s), "essvi": stats(v2, s), "essvi_rho": float(ess.rho(th))})
    kk = np.linspace(-1.5, 1.5, 301)
    cal = min(float(np.min(ess.total_variance(kk, t2) - ess.total_variance(kk, t1))) for t1, t2 in zip(thetas[:-1], thetas[1:]))
    return {"ssvi_params": {"rho": ssvi.rho, "eta": ssvi.eta, "gamma": ssvi.gamma},
            "essvi_params": {"rho0": ess.rho0, "rho1": ess.rho1, "eta": ess.eta, "gamma": ess.gamma},
            "essvi_min_calendar_spread": cal, "slices": rows}, ess, thetas


def raw_arbitrage(sl):
    out = []
    for label, name, _, s in sl:
        q = {}
        for K, kind, bid, ask in read_quotes(RAW / name, "SPX2"):
            if bid > 0 and ask > bid and 0.6 * s.forward < K < 1.3 * s.forward:
                q.setdefault(K, {})[kind] = (bid, ask)
        K, bid, ask = [], [], []
        for k in sorted(q):
            side = "P" if k < s.forward else "C"
            if side not in q[k]:
                continue
            b, a = q[k][side]
            shift = s.discount * (s.forward - k) if side == "P" else 0.0
            K.append(k)
            bid.append(b + shift)
            ask.append(a + shift)
        K, bid, ask = np.array(K), np.array(bid), np.array(ask)
        mid = 0.5 * (bid + ask)
        raw = arbitrage_violations(K, mid, s.discount)
        t0 = time.perf_counter()
        clean, res = arbitrage_free_calls(K, mid, s.forward, s.discount, weights=1.0 / np.maximum(ask - bid, 0.05) ** 2)
        t_fix = time.perf_counter() - t0
        adj = clean - mid
        half = 0.5 * (ask - bid)
        out.append({"expiry": label, "otm_quotes_as_calls": int(len(K)), "raw_mid_violations": raw, "after_repair": arbitrage_violations(K, clean, s.discount),
                    "solver_status": int(res.status), "repair_seconds": t_fix,
                    "quotes_moved_over_1_cent": int(np.sum(np.abs(adj) > 0.01)), "max_move_dollars": float(np.max(np.abs(adj))),
                    "median_move_of_moved_dollars": float(np.median(np.abs(adj[np.abs(adj) > 0.01]))) if np.any(np.abs(adj) > 0.01) else 0.0,
                    "max_move_in_half_spreads": float(np.max(np.abs(adj) / half)), "repaired_inside_bid_ask": float(np.mean((clean >= bid - 1e-6) & (clean <= ask + 1e-6))),
                    "worst_strike": float(K[np.argmax(np.abs(adj))])})
    return out


def constrained_svi(sl, keep):
    rows = []
    kk = np.linspace(-1.5, 1.5, 301)
    for label, *_, s in sl:
        f = keep[label]["svi"]
        g0 = float(f.durrleman_g(kk).min())
        t0 = time.perf_counter()
        c = fit_svi_arbitrage_free(s.k, s.total_variance, weights=weights(s), x0=(f.a, f.b, f.rho, f.m, f.sigma))
        rows.append({"expiry": label, "unconstrained_min_g": g0, "unconstrained": stats(f.implied_vol(s.k, s.expiry), s),
                     "constrained_min_g": float(c.durrleman_g(kk).min()), "constrained": stats(c.implied_vol(s.k, s.expiry), s),
                     "fit_seconds": time.perf_counter() - t0, "b_times_1_plus_abs_rho": float(c.b * (1 + abs(c.rho)))})
        keep[label]["svi_af"] = c
    return rows


def interpolation(sl, keep):
    target = dt.date(2027, 2, 19)
    k = np.round(np.linspace(-0.3, 0.1, 9), 4)
    Tcal = np.array([(e - TODAY).days / 365.0 for _, _, e, _ in sl])
    W = [keep[l]["svi_af"].total_variance(k) for l, *_ in sl]
    clock = VarianceClock(non_trading_day_weight=0.15)
    Tbus = np.array([clock.variance_time(TODAY, e) for _, _, e, _ in sl])
    tc, tb = (target - TODAY).days / 365.0, clock.variance_time(TODAY, target)
    w_cal = interpolate_total_variance(k, tc, Tcal, W)
    w_bus = interpolate_total_variance(k, tb, Tbus, W)
    v_cal, v_bus = np.sqrt(w_cal / tc), np.sqrt(w_bus / tc)
    ev = VarianceClock(non_trading_day_weight=0.15, event_weights=((dt.date(2027, 2, 10), 2.0),))
    Tev = np.array([ev.variance_time(TODAY, e) for _, _, e, _ in sl])
    w_ev = interpolate_total_variance(k, ev.variance_time(TODAY, target), Tev, W)
    return {"target": str(target), "calendar_years": tc, "business_variance_years": tb, "k": k.tolist(),
            "vol_calendar_interp": v_cal.tolist(), "vol_business_interp": v_bus.tolist(),
            "atm_vol_calendar": float(np.sqrt(interpolate_total_variance(0, tc, Tcal, [keep[l]["svi_af"].total_variance(0.0) for l, *_ in sl]) / tc)),
            "atm_vol_business": float(np.sqrt(interpolate_total_variance(0, tb, Tbus, [keep[l]["svi_af"].total_variance(0.0) for l, *_ in sl]) / tc)),
            "atm_vol_business_plus_event": float(np.sqrt(interpolate_total_variance(0, ev.variance_time(TODAY, target), Tev, [keep[l]["svi_af"].total_variance(0.0) for l, *_ in sl]) / tc)),
            "event_assumption": "one extra variance day of weight 2 on 10 Feb 2027 (hypothetical macro release)"}


def wings(sl, keep):
    rows = []
    for label, *_, s in sl:
        f = keep[label]["svi_af"]
        left, right = f.b * (1 - f.rho), f.b * (1 + f.rho)
        p_right = float(lee_max_moment_from_slope(right))
        q_left = float(lee_max_moment_from_slope(left))
        rows.append({"expiry": label, "left_slope": float(left), "right_slope": float(right),
                     "max_moment_of_S": 1 + p_right, "max_negative_moment": q_left,
                     "benaim_friz_right_tail_index": 1 + p_right, "benaim_friz_left_tail_index": q_left,
                     "left_slope_vs_lee_bound_2": float(left / 2)})
    return rows


def figure(sl, keep, surf, ess, thetas):
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (label, *_, s), th in zip(axes.ravel(), sl, thetas):
        d = keep[label]
        ax.fill_between(s.strikes, 100 * s.bid_vol, 100 * s.ask_vol, color="0.85", label="bid-ask")
        ax.plot(s.strikes, 100 * d["svi_af"].implied_vol(s.k, s.expiry), label="SVI (arb-free)")
        ax.plot(s.strikes, 100 * d["ob"], label="SABR (Obloj)")
        ax.plot(s.strikes, 100 * d["vv"], "--", label="vanna-volga")
        ax.plot(s.strikes, 100 * np.sqrt(ess.total_variance(s.k, th) / s.expiry), ":", label="eSSVI")
        ax.scatter([p[0] for p in d["pill"]], [100 * p[1] for p in d["pill"]], color="k", s=15, zorder=5)
        ax.set_title(f"SPX {label}")
        ax.set_ylabel("implied vol (%)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "e23_smile_methods.png", dpi=110)
    plt.close(fig)


def main():
    sl = slices()
    fits, keep = smile_fits(sl)
    surf, ess, thetas = surfaces(sl)
    arb = raw_arbitrage(sl)
    csvi = constrained_svi(sl, keep)
    interp = interpolation(sl, keep)
    wing = wings(sl, keep)
    figure(sl, keep, surf, ess, thetas)
    res = {"smile_methods": fits, "surface": surf, "raw_mid_arbitrage_and_repair": arb, "arbitrage_free_svi": csvi,
           "total_variance_interpolation": interp, "lee_wings": wing}
    OUT.mkdir(exist_ok=True)
    (OUT / "e23_surface_methods.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1)[:9000])


if __name__ == "__main__":
    main()
