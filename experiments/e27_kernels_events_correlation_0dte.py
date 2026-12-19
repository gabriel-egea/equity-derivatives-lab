import csv
import datetime as dt
import json
import math
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.analytics.correlation import average_pairwise_correlation, implied_correlation, rolling_correlation_measures
from edlab.analytics.events import event_moves, ex_event_vol, fit_event_term_structure, implied_event_move, straddle_pnl_vs_move
from edlab.analytics.intraday import implied_vs_realized_daily, minute_profile, variance_clock_fraction, zero_dte_straddle_path
from edlab.analytics.microstructure import noise_variance, realized_kernel, signature_plot, two_scale_rv
from edlab.analytics.termstructure import state_pca
from edlab.data import align, load_series
from edlab.vol.rational import implied_vol_rational

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
QUOTE_DAY = dt.date(2026, 12, 18)
RATE = 0.04


def iso(x):
    t = str(x)
    return t if "-" in t else f"{t[:4]}-{t[4:6]}-{t[6:8]}"


def read_chain(path):
    rows = list(csv.DictReader(open(path)))
    q = {}
    for r in rows:
        k = float(r["strike"])
        bid = float(r["bid"] or 0)
        ask = float(r["ask"] or 0)
        last = float(r["last"] or 0)
        if bid > 0 and ask > bid:
            px = 0.5 * (bid + ask)
        elif r.get("last_trade_date") == "12/18/2026" and last > 0:
            px = last
        else:
            continue
        q.setdefault(k, {})[r["kind"]] = px
    return q


def atm_vol(path, expiry, spot_guess):
    q = read_chain(path)
    T = (expiry - QUOTE_DAY).days / 365.0
    df = math.exp(-RATE * T)
    pairs = sorted((k, v["C"], v["P"]) for k, v in q.items() if "C" in v and "P" in v and 0.9 * spot_guess < k < 1.1 * spot_guess)
    K = np.array([p[0] for p in pairs])
    F_k = K + (np.array([p[1] for p in pairs]) - np.array([p[2] for p in pairs])) / df
    near = np.argsort(np.abs(K - spot_guess))[:6]
    F = float(np.median(F_k[near]))
    vols = []
    for k, c, p in pairs:
        if abs(math.log(k / F)) < 0.03:
            v = implied_vol_rational(c / df, F, k, T) if k >= F else implied_vol_rational(p / df, F, k, T, kind="put")
            vols.append((abs(k - F), k, v))
    vols.sort()
    ks = np.array([x[1] for x in vols[:6]])
    vs = np.array([x[2] for x in vols[:6]])
    order = np.argsort(ks)
    return T, F, float(np.interp(F, ks[order], vs[order]))


def kernels():
    out = {}
    for name, file in (("SPX index", "spx_1min.csv"), ("SPY ETF", "spy_1min.csv")):
        rows = list(csv.DictReader(open(RAW / file)))
        days = sorted({r["datetime"][:10] for r in rows})
        per = []
        for d in days:
            c = np.array([float(r["close"]) for r in rows if r["datetime"].startswith(d)])
            if len(c) < 300:
                continue
            p = np.log(c)
            r = np.diff(p)
            rk, H = realized_kernel(r)
            per.append({"day": d, "n": int(len(r)), "rv_1min": float(np.sum(r ** 2)), "rv_5min": float(np.mean([np.sum(np.diff(p[o::5]) ** 2) for o in range(5)])),
                        "rv_30min": float(np.mean([np.sum(np.diff(p[o::30]) ** 2) for o in range(30)])), "realized_kernel": rk, "kernel_bandwidth": H,
                        "two_scale_rv": float(two_scale_rv(p, 10)), "lag1_autocorr": float(np.corrcoef(r[1:], r[:-1])[0, 1]),
                        "noise_sd_bp": float(1e4 * math.sqrt(noise_variance(r))) if np.corrcoef(r[1:], r[:-1])[0, 1] < 0 else 0.0,
                        "signature": signature_plot(p, [1, 2, 5, 10, 15, 30, 60]).tolist()})
        ann = lambda v: 100 * math.sqrt(252 * v)
        out[name] = {"days": per, "mean_vol_1min": ann(np.mean([x["rv_1min"] for x in per])), "mean_vol_5min": ann(np.mean([x["rv_5min"] for x in per])),
                     "mean_vol_30min": ann(np.mean([x["rv_30min"] for x in per])), "mean_vol_kernel": ann(np.mean([x["realized_kernel"] for x in per])),
                     "mean_vol_tsrv": ann(np.mean([x["two_scale_rv"] for x in per])), "mean_lag1_autocorr": float(np.mean([x["lag1_autocorr"] for x in per]))}
    return out


def earnings():
    files = [("15 Jan 2027", dt.date(2027, 1, 15)), ("22 Jan 2027", dt.date(2027, 1, 22)), ("29 Jan 2027", dt.date(2027, 1, 29)),
             ("19 Feb 2027", dt.date(2027, 2, 19)), ("19 Mar 2027", dt.date(2027, 3, 19))]
    rows = []
    for label, d in files:
        T, F, v = atm_vol(RAW / "aapl_options_20261218" / f"exp{d.strftime('%Y%m%d')}.csv", d, 337.76)
        rows.append({"expiry": label, "T": T, "forward": F, "atm_vol": v})
    t_event = (dt.date(2027, 1, 29) - QUOTE_DAY).days / 365.0 - 0.5 / 365
    two = implied_event_move(rows[1]["T"], rows[1]["atm_vol"], rows[2]["T"], rows[2]["atm_vol"])
    T = np.array([r["T"] for r in rows])
    V = np.array([r["atm_vol"] for r in rows])
    fit = fit_event_term_structure(T, V, t_event)
    clean = ex_event_vol(T, V, t_event, fit["event_sd"])
    ed = [r["report_date"] for r in csv.DictReader(open(RAW / "aapl_earnings_dates.csv"))]
    d, c = load_series("aapl_daily", "adj_close")
    d = np.array([f"{str(x)[:4]}-{str(x)[4:6]}-{str(x)[6:8]}" if "-" not in str(x) else str(x) for x in d])
    moves = event_moves(d, c, ed, "after")
    rets = np.diff(np.log(c))
    normal_days = np.std(rets[-2520:])
    stats = straddle_pnl_vs_move(two["expected_abs_move"], moves)
    recent = straddle_pnl_vs_move(two["expected_abs_move"], moves[-12:])
    return {"term_structure": rows, "event_date_after_close": "2027-01-28", "two_expiry_estimate": two, "least_squares_fit": fit,
            "ex_event_vols": clean.tolist(), "historical": {"n_reports": int(len(moves)), "moves_pct": (100 * moves).tolist(),
                                                              "rms_move": float(np.sqrt(np.mean(moves ** 2))), "normal_day_sd": float(normal_days),
                                                              "vs_implied_all": stats, "vs_implied_last_3y": recent}}


def correlation():
    caps = {"AAPL": 4.908, "MSFT": 3.358, "NVDA": 3.389, "AMZN": 2.859, "GOOGL": 3.473, "META": 1.821}
    spots = {"AAPL": 337.76, "MSFT": 452.15, "NVDA": 141.22, "AMZN": 264.38, "GOOGL": 282.49, "META": 712.46}
    exp = dt.date(2027, 3, 19)
    vols = {}
    for n in caps:
        vols[n] = atm_vol(RAW / "megacap_options_20261218" / f"{n}_exp20270319.csv", exp, spots[n])[2]
    T, F, spx = atm_vol(RAW / "megacap_options_20261218" / "SPX_exp20270319.csv", exp, 7301.33)
    w = np.array([caps[n] for n in caps])
    w = w / w.sum()
    s = np.array([vols[n] for n in caps])
    rho_impl = implied_correlation(spx, w, s)
    ws = w * s
    basket = {f"rho_{r:.3f}": float(math.sqrt(np.sum(ws ** 2) + r * (np.sum(ws) ** 2 - np.sum(ws ** 2)))) for r in (0.0, 0.1338, 0.366, 1.0)}
    rows = list(csv.DictReader(open(RAW / "megacap_daily.csv")))
    dates = [r["date"] for r in rows]
    P = np.array([[float(r[n]) for n in caps] for r in rows])
    R = np.diff(np.log(P), axis=0)
    sd, sc = load_series("spx_daily_ohlc", "close")
    sdates = [f"{str(x)[:4]}-{str(x)[4:6]}-{str(x)[6:8]}" for x in sd]
    idx = {d: i for i, d in enumerate(sdates)}
    keep = [i for i, d in enumerate(dates[1:]) if d in idx and dates[i] in idx]
    spx_r = np.array([math.log(sc[idx[dates[i + 1]]] / sc[idx[dates[i]]]) for i in keep])
    Rk = R[keep]
    meas = rolling_correlation_measures(spx_r, Rk, w, 63)
    pw = meas["pairwise"]
    last = {"pairwise_63d": float(pw[-1]), "basket_formula_63d": float(meas["basket_implied_formula"][-1]),
            "megacap_realized_vols_63d": dict(zip(caps, map(float, Rk[-63:].std(axis=0, ddof=1) * math.sqrt(252))))}
    hist = {"pairwise_median": float(np.median(pw)), "pairwise_p10": float(np.quantile(pw, 0.1)), "pairwise_p90": float(np.quantile(pw, 0.9)),
            "pairwise_max": float(pw.max()), "date_of_max": [dates[1:][i] for i in keep][63 - 1 + int(np.argmax(pw))]}
    vd, vx = load_series("vix_daily")
    vdates = {f"{str(x)[:4]}-{str(x)[4:6]}-{str(x)[6:8]}": v for x, v in zip(vd, vx)}
    kd = [dates[1:][i] for i in keep][62:]
    vv = np.array([vdates.get(x, np.nan) for x in kd])
    ok = np.isfinite(vv)
    corr_vix = float(np.corrcoef(pw[ok], vv[ok])[0, 1])
    dd, dsp = load_series("dspx_daily")
    disp = meas["dispersion"]
    ddates = [iso(x) for x in dd]
    dmap = dict(zip(ddates, dsp))
    pairs = [(dmap[x], 100 * y) for x, y in zip(kd, disp) if x in dmap]
    return {"quote_date": "2026-12-18", "expiry": "19 Mar 2027", "spx_atm_vol": spx, "megacap_atm_vols": vols, "weights_within_top6": dict(zip(caps, w.tolist())),
            "implied_correlation_top6": rho_impl, "top6_basket_implied_vol_by_correlation": basket, "cboe_cor3m_18dec2026": 13.38, "cboe_cor1m_18dec2026": 12.7,
            "realized_now": last, "realized_history_2015_2026": hist, "corr_pairwise_with_vix": corr_vix,
            "dspx_vs_realized_dispersion": {"days": len(pairs), "dspx_mean": float(np.mean([p[0] for p in pairs])),
                                            "realized_megacap_dispersion_mean_vol_pts": float(np.mean([p[1] for p in pairs])),
                                            "dspx_18dec2026": float(dsp[-1]), "realized_dispersion_now": float(100 * disp[-1])},
            "series": {"dates": kd, "pairwise": pw.tolist()}}


def zero_dte():
    d1, v1 = load_series("vix1d_daily")
    rows = list(csv.DictReader(open(RAW / "spx_daily_ohlc.csv")))
    spx = {f"{r['date'][:4]}-{r['date'][4:6]}-{r['date'][6:8]}": (float(r["open"]), float(r["close"])) for r in rows}
    d1 = [iso(x) for x in d1]
    nxt_cc, nxt_oc, imp, imp_dates = [], [], [], []
    for i in range(len(d1) - 1):
        a, b = d1[i], d1[i + 1]
        if a in spx and b in spx:
            nxt_cc.append(math.log(spx[b][1] / spx[a][1]))
            nxt_oc.append(math.log(spx[b][1] / spx[b][0]))
            imp.append(v1[i])
            imp_dates.append(b)
    imp = np.array(imp)
    cc = implied_vs_realized_daily(imp, nxt_cc)
    oc = implied_vs_realized_daily(imp, nxt_oc)
    v9d, v9 = load_series("vix9d_daily")
    m9 = {iso(x): y for x, y in zip(v9d, v9)}
    ratio = np.array([v1[i] / m9[d1[i]] for i in range(len(d1)) if d1[i] in m9])
    weekday = {}
    for k, dstr in enumerate(imp_dates):
        wd = dt.date.fromisoformat(dstr).weekday()
        weekday.setdefault(wd, []).append(imp[k])
    rows1 = list(csv.DictReader(open(RAW / "spx_1min.csv")))
    bins, var = minute_profile([r["datetime"] for r in rows1], [float(r["close"]) for r in rows1])
    frac = variance_clock_fraction(var)
    last_v1 = float(v1[-1])
    flat = zero_dte_straddle_path(7301.33, last_v1 / 100)
    clock = zero_dte_straddle_path(7301.33, last_v1 / 100, var)
    hours = {}
    for h in (1, 2, 3, 4, 5, 6):
        i = min(60 * h, len(clock) - 1)
        hours[f"after_{h}h"] = {"linear_time": float(flat[min(60 * h, len(flat) - 1)]), "variance_clock": float(clock[i])}
    return {"vix1d_days": len(d1), "first": d1[0], "last": d1[-1], "vix1d_last": last_v1, "next_day_close_to_close": cc, "next_day_open_to_close": oc,
            "vix1d_over_vix9d_median": float(np.median(ratio)), "vix1d_over_vix9d_p10_p90": [float(np.quantile(ratio, 0.1)), float(np.quantile(ratio, 0.9))],
            "vix1d_by_weekday_of_target_day": {["Mon", "Tue", "Wed", "Thu", "Fri"][k]: float(np.mean(v)) for k, v in sorted(weekday.items()) if k < 5},
            "intraday_variance_share_first_30min": float(frac[30]), "intraday_variance_share_last_30min": float(1 - frac[-31]),
            "intraday_variance_share_first_hour": float(frac[60]), "straddle_value_path_atm": hours, "straddle_at_open": float(flat[0])}, (bins, var)


def surface_state():
    names = ["vix9d_daily", "vix_daily", "vix3m_daily", "vix6m_daily", "skew_daily"]
    al = align(*[load_series(n) for n in names])
    X = np.vstack([np.asarray(x, float) for x in al[1:]]).T
    dX = np.diff(np.log(X), axis=0)
    lv = state_pca(np.log(X))
    ch = state_pca(dX)
    al2 = align(*[load_series(n) for n in ["vix1d_daily"] + names])
    X2 = np.vstack([np.asarray(x, float) for x in al2[1:]]).T
    ch2 = state_pca(np.diff(np.log(X2), axis=0))
    labels = ["VIX9D", "VIX", "VIX3M", "VIX6M", "SKEW"]
    return {"days": int(len(X)), "first": str(al[0][0]), "labels": labels, "levels": {"explained": lv["explained"].tolist(), "loadings": lv["loadings"].tolist()},
            "daily_changes": {"explained": ch["explained"].tolist(), "loadings": ch["loadings"].tolist()},
            "with_vix1d_since_2023": {"days": int(len(X2)), "labels": ["VIX1D"] + labels, "explained": ch2["explained"].tolist(), "loadings": ch2["loadings"].tolist()},
            "corr_skew_change_with_vix_change": float(np.corrcoef(dX[:, 4], dX[:, 1])[0, 1])}


def figure(k, corr, prof):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    steps = [1, 2, 5, 10, 15, 30, 60]
    for name, c in (("SPX index", "C0"), ("SPY ETF", "C1")):
        sig = np.mean([d["signature"] for d in k[name]["days"]], axis=0)
        ax[0].plot(steps, 100 * np.sqrt(252 * sig), "o-", color=c, label=name)
        ax[0].axhline(k[name]["mean_vol_kernel"], color=c, ls="--", lw=0.8)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("sampling interval (minutes)")
    ax[0].set_ylabel("annualized realized vol (%)")
    ax[0].set_title("Signature plot, 14-18 Dec 2026 (dashed: realized kernel)")
    ax[0].legend()
    s = corr["series"]
    dd = np.array([np.datetime64(x) for x in s["dates"]])
    ax[1].plot(dd, s["pairwise"], lw=0.7)
    ax[1].axhline(corr["cboe_cor3m_18dec2026"] / 100, color="r", ls="--", label="Cboe COR3M, 18 Dec 2026")
    ax[1].set_title("63-day realized correlation, 6 megacaps")
    ax[1].legend()
    bins, var = prof
    ax[2].plot((bins - 570) / 60, 100 * np.sqrt(var * 390 * 252), lw=0.8)
    ax[2].set_xlabel("hours since open")
    ax[2].set_ylabel("annualized vol by minute (%)")
    ax[2].set_title("SPX intraday vol profile, 14-18 Dec 2026")
    fig.tight_layout()
    fig.savefig(OUT / "e27_kernels_correlation_0dte.png", dpi=110)
    plt.close(fig)


def main():
    k = kernels()
    e = earnings()
    c = correlation()
    z, prof = zero_dte()
    s = surface_state()
    figure(k, c, prof)
    res = {"realized_kernels": k, "earnings_aapl": e, "implied_correlation": {kk: v for kk, v in c.items() if kk != "series"}, "zero_dte": z, "vol_state_pca": s}
    (OUT / "e27_kernels_events_correlation_0dte.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1)[:12000])


if __name__ == "__main__":
    main()
