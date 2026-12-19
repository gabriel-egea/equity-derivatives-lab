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
from scipy.optimize import least_squares

from edlab.data import align, load_series
from edlab.formulas.black import black_price
from edlab.methods.fourier import cf_kou, cf_merton, cos_price
from edlab.methods.pde import dupire_forward_pde
from edlab.market.chain import build_slice
from edlab.models.localvol import AndreasenHuge, SliceSurface, simulate_local_vol_curve
from edlab.vol.implied import implied_vol_bachelier
from edlab.vol.rational import implied_vol_rational
from edlab.vol.sabr import bartlett_delta, fit_normal_sabr, fit_sabr, normal_sabr_vol, obloj, simulate_sabr
from edlab.vol.smoothing import fit_svi_arbitrage_free
from edlab.vol.svi import fit_svi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
TODAY = dt.date(2026, 12, 14)
S0 = 6988.5
CHAINS = (("spx_20261214_exp20270115.csv", dt.date(2027, 1, 15), "15 Jan 2027"), ("spx_20261214_exp20270319.csv", dt.date(2027, 3, 19), "19 Mar 2027"),
          ("spx_20261214_exp20270617.csv", dt.date(2027, 6, 17), "17 Jun 2027"), ("spx_20261214_exp20271217.csv", dt.date(2027, 12, 17), "17 Dec 2027"))


def weights(s):
    width = np.maximum(s.ask_vol - s.bid_vol, 0.002)
    return 1.0 / (2.0 * s.mid_vol * s.expiry * width) ** 2


def stats(v, s):
    v = np.asarray(v, float)
    err = 100 * (v - s.mid_vol)
    inside = (v >= s.bid_vol - 1e-4) & (v <= s.ask_vol + 1e-4)
    return {"rmse_vol_pts": float(np.sqrt(np.nanmean(err ** 2))), "max_abs_err_vol_pts": float(np.nanmax(np.abs(err))), "inside_bid_ask": float(np.nanmean(inside))}


def load():
    sl = []
    for name, exp, label in CHAINS:
        s = build_slice(RAW / name, (exp - TODAY).days / 365.0, "SPX2", min_moneyness=0.6, max_moneyness=1.3)
        f = fit_svi(s.k, s.total_variance, weights=weights(s))
        af = fit_svi_arbitrage_free(s.k, s.total_variance, weights=weights(s), x0=(f.a, f.b, f.rho, f.m, f.sigma))
        sl.append((label, exp, s, af))
    return sl


def iv_otm(prices_call, F, K, T, DF):
    out = []
    for c, k in zip(prices_call, K):
        if k < F:
            out.append(implied_vol_rational(max(c - DF * (F - k), 1e-12) / DF, F, k, T, kind="put"))
        else:
            out.append(implied_vol_rational(max(c, 1e-12) / DF, F, k, T))
    return np.array(out)


def local_vol_section(sl):
    surf = SliceSurface(S0, [s.expiry for _, _, s, _ in sl], [f for *_, f in sl], [s.forward for _, _, s, _ in sl], [s.discount for _, _, s, _ in sl])
    rows = []
    T_last = sl[-1][2].expiry
    t0 = time.perf_counter()
    pde_res = {}
    for label, _, s, f in sl:
        T = s.expiry
        r = -math.log(s.discount) / T
        q = r - math.log(s.forward / S0) / T
        Kg, C = dupire_forward_pde(S0, T, r, q, lambda k, t: surf.local_vol(k, t), n_space=600, n_time=max(100, int(400 * T)))
        c = np.interp(s.strikes, Kg, C)
        pde_res[label] = iv_otm(c, s.forward, s.strikes, T, s.discount)
    t_pde = time.perf_counter() - t0
    grid = np.unique(np.concatenate([np.linspace(0, T_last, 505), [s.expiry for _, _, s, _ in sl]]))
    t0 = time.perf_counter()
    paths = simulate_local_vol_curve(surf, grid, 100_000, seed=11)
    t_mc = time.perf_counter() - t0
    for label, _, s, f in sl:
        T = s.expiry
        i = int(np.argmin(np.abs(grid - T)))
        ST = paths[:, i] * s.forward / np.mean(paths[:, i])
        c = np.array([np.mean(np.maximum(ST - k, 0.0)) for k in s.strikes]) * s.discount
        mc = iv_otm(c, s.forward, s.strikes, T, s.discount)
        rows.append({"expiry": label, "svi_surface": stats(f.implied_vol(s.k, T), s), "lv_dupire_pde": stats(pde_res[label], s),
                     "lv_monte_carlo": stats(mc, s),
                     "pde_minus_svi_max_vol_pts": float(100 * np.nanmax(np.abs(pde_res[label] - f.implied_vol(s.k, T))))})
    grid_k = np.linspace(-0.4, 0.2, 61)
    tt = np.linspace(0.02, 1.0, 50)
    lv = np.array([[float(surf.local_vol(S0 * math.exp(k) * float(surf.forward(t)) / S0, t)) for k in grid_k] for t in tt])
    atm = {f"{t:.2f}y": float(surf.local_vol(np.array([float(surf.forward(t))]), t)[0]) for t in (0.05, 0.25, 0.5, 1.0)}
    ratio = []
    for label, _, s, f in sl:
        lv_skew = (float(surf.local_vol(np.array([s.forward * math.exp(0.02)]), s.expiry * 0.5)[0]) - float(surf.local_vol(np.array([s.forward * math.exp(-0.02)]), s.expiry * 0.5)[0])) / 0.04
        iv_skew = (float(f.implied_vol(0.02, s.expiry)) - float(f.implied_vol(-0.02, s.expiry))) / 0.04
        ratio.append({"expiry": label, "implied_atm_skew": iv_skew, "local_vol_skew_at_half_maturity": lv_skew, "ratio": lv_skew / iv_skew})
    return surf, {"pde_seconds_all_slices": t_pde, "mc_seconds_100k_paths": t_mc, "slices": rows, "atm_local_vol": atm, "skew_ratio": ratio}, (grid_k, tt, lv)


def andreasen_huge(sl, surf):
    ah = AndreasenHuge()
    rows = []
    t0 = time.perf_counter()
    for label, _, s, f in sl:
        x = s.strikes / s.forward
        nodes = np.unique(np.concatenate([np.quantile(x, np.linspace(0, 1, 12)), [1.0]]))
        vw = 1.0 / np.maximum(s.ask_vol - s.bid_vol, 0.002) ** 2
        ah.add_expiry(s.expiry, x, s.mid_vol, nodes=nodes, weights=vw / vw.mean())
        v = ah.implied_vol(x, s.expiry)
        c = ah.prices[-1]
        sl_ = np.diff(c) / np.diff(ah.x)
        rows.append({"expiry": label, **stats(v, s), "nodes": int(len(nodes)), "arbitrage_free_on_grid": bool(np.all(sl_ <= 1e-12) and np.all(np.diff(sl_) >= -1e-10))})
    elapsed = time.perf_counter() - t0
    feb = dt.date(2027, 2, 19)
    Tf = (feb - TODAY).days / 365.0
    atm_feb = float(ah.implied_vol(np.array([1.0]), Tf)[0])
    return {"slices": rows, "total_seconds": elapsed, "atm_vol_19feb2027": atm_feb,
            "svi_total_variance_atm_19feb2027": float(math.sqrt(surf.total_variance(0.0, Tf) / Tf))}


def normal_sabr_section(sl):
    rows = []
    for label, _, s, f in sl:
        T = s.expiry
        prices = black_price(s.forward, s.strikes, T, s.mid_vol)
        kinds = np.where(s.strikes < s.forward, "put", "call")
        prices = np.where(kinds == "put", black_price(s.forward, s.strikes, T, s.mid_vol, 1.0, "put"), prices)
        nv = np.array([implied_vol_bachelier(p, s.forward, k, T, 1.0, kd) for p, k, kd in zip(prices, s.strikes, kinds)])
        ok = np.isfinite(nv)
        pn = fit_normal_sabr(s.forward, s.strikes[ok], T, nv[ok])
        fitted = normal_sabr_vol(s.forward, s.strikes[ok], T, pn["alpha"], pn["rho"], pn["nu"])
        from edlab.formulas.bachelier import bachelier_price
        back_prices = np.array([bachelier_price(s.forward, k, T, v, 1.0, kd) for k, v, kd in zip(s.strikes[ok], fitted, kinds[ok])])
        lv = np.array([implied_vol_rational(max(p, 1e-12), s.forward, k, T, kind=kd) for p, k, kd in zip(back_prices, s.strikes[ok], kinds[ok])])
        sub = type("S", (), {"mid_vol": s.mid_vol[ok], "bid_vol": s.bid_vol[ok], "ask_vol": s.ask_vol[ok]})
        rows.append({"expiry": label, "normal_sabr_params": pn, "normal_vol_atm_index_points": float(np.interp(s.forward, s.strikes[ok], nv[ok])),
                     "normal_vol_range_index_points": [float(nv[ok].min()), float(nv[ok].max())], **stats(lv, sub)})
    return rows


def sabr_formula_vs_dynamics(sl):
    rows = []
    for label, _, s, f in sl:
        T = s.expiry
        vw = 1.0 / np.maximum(s.ask_vol - s.bid_vol, 0.002) ** 2
        p = fit_sabr(s.forward, s.strikes, T, s.mid_vol, beta=1.0, weights=vw)
        steps = max(100, int(800 * T))
        FT = simulate_sabr(s.forward, T, p["alpha"], 1.0, p["rho"], p["nu"], steps, 200_000, seed=21)
        FT = FT * s.forward / FT.mean()
        sel = (s.strikes > 0.75 * s.forward) & (s.strikes < 1.15 * s.forward)
        K = s.strikes[sel]
        mc = []
        for k in K:
            if k < s.forward:
                mc.append(implied_vol_rational(np.mean(np.maximum(k - FT, 0.0)), s.forward, k, T, kind="put"))
            else:
                mc.append(implied_vol_rational(np.mean(np.maximum(FT - k, 0.0)), s.forward, k, T))
        mc = np.array(mc)
        form = obloj(s.forward, K, T, p["alpha"], 1.0, p["rho"], p["nu"])
        sub = type("S", (), {"mid_vol": s.mid_vol[sel], "bid_vol": s.bid_vol[sel], "ask_vol": s.ask_vol[sel]})
        rows.append({"expiry": label, "params": p, "nu2T": p["nu"] ** 2 * T, "formula": stats(form, sub), "monte_carlo_same_params": stats(mc, sub),
                     "max_formula_minus_mc_vol_pts": float(100 * np.max(np.abs(form - mc))), "worst_strike": float(K[np.argmax(np.abs(form - mc))]),
                     "atm_formula_minus_mc_vol_pts": float(100 * (np.interp(s.forward, K, form) - np.interp(s.forward, K, mc)))})
    return rows


def dynamics_vs_market(sl):
    vd, vix = load_series("vix_daily")
    sd, spx = load_series("spx_daily_ohlc")
    d, v, sp = align((vd, vix), (sd, spx))
    r = np.diff(np.log(sp))
    dv = np.diff(v) / 100.0
    slope_all = float(np.polyfit(r, dv, 1)[0])
    recent = d[1:] >= (d[-1] - 30000 if isinstance(d[0], (int, np.integer)) else d[-1])
    last = slice(-504, None)
    slope_2y = float(np.polyfit(r[last], dv[last], 1)[0])
    label, _, s, f = sl[0]
    skew_1m = (float(f.implied_vol(0.02, s.expiry)) - float(f.implied_vol(-0.02, s.expiry))) / 0.04
    vw = 1.0 / np.maximum(s.ask_vol - s.bid_vol, 0.002) ** 2
    p = fit_sabr(s.forward, s.strikes, s.expiry, s.mid_vol, beta=1.0, weights=vw)
    sabr_pred = p["rho"] * p["nu"]
    label2, _, s2, f2 = sl[1]
    p2 = fit_sabr(s2.forward, s2.strikes, s2.expiry, s2.mid_vol, beta=1.0, weights=1.0 / np.maximum(s2.ask_vol - s2.bid_vol, 0.002) ** 2)
    K25 = 6563.6
    v25 = float(np.interp(K25, s2.strikes, s2.mid_vol))
    T2 = s2.expiry
    from scipy.stats import norm
    d1 = (math.log(s2.forward / K25) + 0.5 * v25 ** 2 * T2) / (v25 * math.sqrt(T2))
    sticky_strike = float(norm.cdf(d1) - 1)
    h = 1e-4
    def put_px(Fx, alpha):
        return black_price(Fx, K25, T2, obloj(Fx, K25, T2, alpha, 1.0, p2["rho"], p2["nu"]), 1.0, "put")
    sabr_alpha_fixed = (put_px(s2.forward * (1 + h), p2["alpha"]) - put_px(s2.forward * (1 - h), p2["alpha"])) / (2 * h * s2.forward)
    bart = float(bartlett_delta(s2.forward, K25, T2, p2, kind="put"))
    skew_k = (float(f2.implied_vol(math.log(K25 / s2.forward) + 0.01, T2)) - float(f2.implied_vol(math.log(K25 / s2.forward) - 0.01, T2))) / 0.02
    vega = s2.forward * norm.pdf(d1) * math.sqrt(T2)
    sticky_moneyness = sticky_strike - vega * skew_k / s2.forward
    return {"vix_change_per_unit_log_return_since_2004": slope_all, "vix_change_per_unit_log_return_last_2y": slope_2y,
            "one_month_atm_skew_dvol_dk": skew_1m, "skew_stickiness_ratio_since_2004": slope_all / skew_1m, "skew_stickiness_ratio_last_2y": slope_2y / skew_1m,
            "sabr_beta1_predicted_atm_change_rho_nu": sabr_pred, "sabr_predicted_ratio": sabr_pred / skew_1m,
            "delta_25d_put_mar": {"strike": K25, "sticky_strike_black": sticky_strike, "sticky_moneyness": float(sticky_moneyness),
                                   "sabr_alpha_fixed": float(sabr_alpha_fixed), "sabr_bartlett": bart}}


def jump_models(sl):
    rows = []
    for label, _, s, f in sl[:2]:
        T = s.expiry
        F, DF = s.forward, s.discount
        K = s.strikes
        put = K < F
        target = np.where(put, black_price(F, K, T, s.mid_vol, DF, "put"), black_price(F, K, T, s.mid_vol, DF, "call"))
        from scipy.stats import norm
        d1 = (np.log(F / K) + 0.5 * s.mid_vol ** 2 * T) / (s.mid_vol * math.sqrt(T))
        vega = DF * F * norm.pdf(d1) * math.sqrt(T)
        w = 1.0 / np.maximum(s.ask_vol - s.bid_vol, 0.002)
        models = {"Kou": (lambda p: cf_kou(*p, T), [0.1, 3.0, 0.3, 30.0, 8.0], ([0.01, 0.0, 0.01, 1.01, 0.5], [0.6, 50.0, 0.99, 200.0, 100.0]), ["sigma", "lambda", "p_up", "eta_up", "eta_down"]),
                  "Merton": (lambda p: cf_merton(*p, T), [0.1, 1.0, -0.1, 0.1], ([0.01, 0.0, -0.6, 0.01], [0.6, 30.0, 0.3, 0.6]), ["sigma", "lambda", "mu_j", "sigma_j"])}
        out = {"expiry": label}
        for name, (make, x0, bounds, names) in models.items():
            def resid(p):
                c = cos_price(make(p), F, K, T, DF, N=512)
                m = np.where(put, c - DF * (F - K), c)
                r = (m - target) / vega * w
                return np.where(np.isfinite(r), r, 1e3)
            rng = np.random.default_rng(1)
            lo, hi = np.array(bounds[0]), np.array(bounds[1])
            best = None
            t0 = time.perf_counter()
            for st in [np.array(x0)] + [lo + (hi - lo) * rng.random(len(lo)) for _ in range(5)]:
                res = least_squares(resid, st, bounds=bounds, x_scale="jac", max_nfev=400)
                if best is None or res.cost < best.cost:
                    best = res
            c = cos_price(make(best.x), F, K, T, DF, N=512)
            vols = iv_otm(c, F, K, T, DF)
            info = dict(zip(names, map(float, best.x)))
            if name == "Kou":
                info["mean_down_jump"] = -1 / info["eta_down"]
                info["mean_up_jump"] = 1 / info["eta_up"]
                info["jumps_per_year"] = info["lambda"]
            out[name] = {"params": info, **stats(vols, s), "fit_seconds": time.perf_counter() - t0}
        rows.append(out)
    return rows


def figure(lvgrid, sl, surf):
    grid_k, tt, lv = lvgrid
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for t, row in zip(tt, lv):
        pass
    for tsel in (0.05, 0.25, 0.5, 1.0):
        i = int(np.argmin(np.abs(tt - tsel)))
        ax[0].plot(grid_k, 100 * lv[i], label=f"local vol, t={tt[i]:.2f}y")
    label, _, s, f = sl[-1]
    ax[0].plot(grid_k, 100 * f.implied_vol(grid_k, s.expiry), "k--", label="implied vol, 1y")
    ax[0].set_xlabel("log-moneyness k")
    ax[0].set_ylabel("vol (%)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("SPX local vol from arbitrage-free SVI")
    im = ax[1].imshow(100 * lv, aspect="auto", origin="lower", extent=[grid_k[0], grid_k[-1], tt[0], tt[-1]], cmap="viridis")
    fig.colorbar(im, ax=ax[1], label="local vol (%)")
    ax[1].set_xlabel("log-moneyness k")
    ax[1].set_ylabel("t (years)")
    fig.tight_layout()
    fig.savefig(OUT / "e24_local_vol.png", dpi=110)
    plt.close(fig)


def main():
    sl = load()
    surf, lv, lvgrid = local_vol_section(sl)
    res = {"local_vol": lv, "andreasen_huge": andreasen_huge(sl, surf), "normal_sabr": normal_sabr_section(sl),
           "sabr_formula_vs_dynamics": sabr_formula_vs_dynamics(sl), "sabr_dynamics_vs_market": dynamics_vs_market(sl), "jump_models": jump_models(sl)}
    figure(lvgrid, sl, surf)
    (OUT / "e24_local_vol_sabr_kou.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
