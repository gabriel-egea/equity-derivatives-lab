import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.analytics.garch_ext import fit_egarch, fit_gjr
from edlab.analytics.jumps import bns_jump_test, variance_split_overnight
from edlab.analytics.realized import fit_garch11
from edlab.analytics.termstructure import episodes, pca
from edlab.data import RAW, align, load_series
from edlab.formulas.black import black_price
from edlab.market.chain import build_slice
from edlab.vol.moments import bkm_moments, cboe_skew_index, delta_skew_metrics
from edlab.vol.svi import fit_svi

OUT = Path(__file__).resolve().parents[1] / "results"
CHAINS = (("spx_20261214_exp20270115.csv", 32, "15 Jan 2027"), ("spx_20261214_exp20270319.csv", 95, "19 Mar 2027"),
          ("spx_20261214_exp20270617.csv", 185, "17 Jun 2027"), ("spx_20261214_exp20271217.csv", 368, "17 Dec 2027"))


def term_structure():
    d, v9, v30, v3m, v6m = align(load_series("vix9d_daily"), load_series("vix_daily"), load_series("vix3m_daily"), load_series("vix6m_daily"))
    ds, spx = load_series("spx_daily_ohlc")
    back = v30 > v3m
    starts, lengths = episodes(back)
    fwd = []
    idx = np.searchsorted(ds, d)
    for i, j in enumerate(idx):
        fwd.append(spx[j + 21] / spx[j] - 1 if j + 21 < len(spx) else np.nan)
    fwd = np.array(fwd)
    ratio = v30 / v3m
    buckets = {}
    for lo, hi, lab in ((0, 0.85, "VIX/VIX3M < 0.85 (steep contango)"), (0.85, 0.95, "0.85-0.95"), (0.95, 1.0, "0.95-1.00"), (1.0, 1.1, "1.00-1.10 (inverted)"), (1.1, 9, "> 1.10 (deeply inverted)")):
        m = (ratio >= lo) & (ratio < hi) & np.isfinite(fwd)
        buckets[lab] = {"share_of_days": float(m.mean()), "mean_next_21d_spx_return_pct": float(100 * fwd[m].mean()),
                        "share_next_21d_negative": float((fwd[m] < 0).mean())}
    X = np.diff(np.log(np.column_stack([v9, v30, v3m, v6m])), axis=0)
    p = pca(X)
    longest = int(np.argmax(lengths))
    return {"period": [int(d[0]), int(d[-1])], "days": int(len(d)), "share_backwardation_vix_gt_vix3m": float(back.mean()),
            "average_vix_over_vix3m": float(ratio.mean()), "inversion_episodes": int(len(starts)),
            "longest_inversion": {"start": int(d[starts[longest]]), "days": int(lengths[longest])},
            "latest": {"date": int(d[-1]), "vix9d": float(v9[-1]), "vix": float(v30[-1]), "vix3m": float(v3m[-1]), "vix6m": float(v6m[-1])},
            "next_21d_return_by_slope": buckets,
            "pca_daily_log_changes": {"tenors": ["9D", "30D", "3M", "6M"], "explained": p["explained"].tolist(), "loadings": p["loadings"].round(3).tolist()}}


def vol_of_vol():
    d, vix, vvix = align(load_series("vix_daily"), load_series("vvix_daily"))
    lv = np.diff(np.log(vix))
    real = np.array([np.std(lv[i + 1:i + 22]) * math.sqrt(252) if i + 22 <= len(lv) else np.nan for i in range(len(lv))])
    imp = vvix[:-1] / 100
    m = np.isfinite(real)
    b = np.polyfit(np.log(vix[:-1][m]), np.log(vvix[:-1][m]), 1)[0]
    return {"period": [int(d[0]), int(d[-1])], "mean_vvix": float(vvix.mean()), "mean_realized_vol_of_vix_next_21d": float(100 * np.nanmean(real)),
            "vol_of_vol_premium_pts": float(100 * np.nanmean(imp[m] - real[m])), "share_days_vvix_above_realized": float(np.mean(imp[m] > real[m])),
            "elasticity_vvix_to_vix": float(b), "corr_vix_vvix_log_changes": float(np.corrcoef(lv, np.diff(np.log(vvix)))[0, 1]),
            "latest_vvix": float(vvix[-1])}


def skew_index_and_bkm():
    ds, sk = load_series("skew_daily")
    rows = []
    for name, days, label in CHAINS:
        T = days / 365
        s = build_slice(RAW / name, T, "SPX2", min_moneyness=0.3, max_moneyness=1.6, max_rel_spread=2.0)
        C = black_price(s.forward, s.strikes, T, s.mid_vol, s.discount, "call")
        P = black_price(s.forward, s.strikes, T, s.mid_vol, s.discount, "put")
        m = bkm_moments(s.strikes, C, P, s.forward, T, s.discount)
        s2 = build_slice(RAW / name, T, "SPX2")
        w = np.maximum(s2.ask_vol - s2.bid_vol, 0.002)
        fit = fit_svi(s2.k, s2.total_variance, weights=1.0 / (2 * s2.mid_vol * T * w) ** 2)
        dm = delta_skew_metrics(lambda k: float(fit.implied_vol(k, T)), s2.forward, T)
        rows.append({"expiry": label, "bkm_vol": m["vol"], "bkm_skewness": m["skewness"], "bkm_kurtosis": m["kurtosis"],
                     "skew_index_equivalent": cboe_skew_index(m["skewness"]), "atm_vol": dm["atm"],
                     "rr25_vol_pts": 100 * dm["rr25"], "bf25_vol_pts": 100 * dm["bf25"], "rr10_vol_pts": 100 * dm["rr10"], "bf10_vol_pts": 100 * dm["bf10"]})
    i = int(np.searchsorted(ds, 20261214))
    d2, spx = load_series("spx_daily_ohlc")
    lr = np.diff(np.log(spx))
    r21 = np.array([lr[i:i + 21].sum() for i in range(0, len(lr) - 21)])
    from scipy.stats import skew as sskew
    dd, skw, px = align((ds, sk), (d2, spx))
    fwd = np.array([px[j + 21] / px[j] - 1 if j + 21 < len(px) else np.nan for j in range(len(px))])
    q = np.nanquantile(skw, [0.2, 0.8])
    tail = {"SKEW bottom quintile": float(np.nanmean(fwd[skw <= q[0]] < -0.05)), "SKEW top quintile": float(np.nanmean(fwd[skw >= q[1]] < -0.05)),
            "all days": float(np.nanmean(fwd < -0.05))}
    return {"cboe_skew_on_20261214": float(sk[i]), "slices": rows, "realized_skewness_21d_log_returns_2004_2026": float(sskew(r21)),
            "realized_skewness_daily": float(sskew(lr)), "average_skew_index": float(sk.mean()),
            "implied_skewness_from_average_skew_index": float((100 - sk.mean()) / 10), "prob_spx_falls_5pct_next_21d": tail}


def garch_family():
    d, spx = load_series("spx_daily_ohlc")
    r = np.diff(np.log(spx))
    r = r - r.mean()
    g = fit_garch11(r)
    gjr, ll1 = fit_gjr(r)
    eg, ll2 = fit_egarch(r)
    from edlab.analytics.garch_ext import GJR
    base = GJR(g.omega, g.alpha, 0.0, g.beta)
    ll0 = -0.5 * np.sum(np.log(2 * math.pi * base.variances(r)[:-1]) + r * r / base.variances(r)[:-1])
    h = 0.01 ** 2
    shocks = np.array([-0.03, 0.03])
    out = {"garch11": {"alpha": g.alpha, "beta": g.beta, "loglik": float(ll0), "aic": float(2 * 3 - 2 * ll0)},
           "gjr": {"alpha": gjr.alpha, "gamma": gjr.gamma, "beta": gjr.beta, "persistence": gjr.persistence, "loglik": float(ll1), "aic": float(2 * 4 - 2 * ll1),
                   "news_impact_vol_after_minus3_plus3_pct": (100 * np.sqrt(252 * gjr.news_impact(shocks, h))).tolist()},
           "egarch": {"alpha": eg.alpha, "gamma": eg.gamma, "beta": eg.beta, "loglik": float(ll2), "aic": float(2 * 4 - 2 * ll2),
                      "news_impact_vol_after_minus3_plus3_pct": (100 * np.sqrt(252 * eg.news_impact(shocks, h))).tolist()}}
    n = len(r)
    cut = n // 2
    preds = {}
    for name, model in (("GARCH", base), ("GJR", gjr), ("EGARCH", eg)):
        hv = model.variances(r)
        f, real = [], []
        for t in range(cut, n - 21, 5):
            f.append(math.sqrt(252 * np.mean(model.forecast(hv[t], 21))))
            real.append(math.sqrt(252 * np.mean(r[t:t + 21] ** 2)))
        f, real = np.array(f), np.array(real)
        preds[name] = {"mae_vol_pts": float(100 * np.mean(np.abs(f - real))), "bias_vol_pts": float(100 * np.mean(f - real))}
    out["out_of_sample_21d_vol_forecast_second_half"] = preds
    return out


def intraday():
    rows = [l.strip().split(",") for l in open(RAW / "spx_5min.csv").read().splitlines()[1:]]
    ts = [r[0] for r in rows]
    close = np.array([float(r[4]) for r in rows])
    days = np.array([t[:10] for t in ts])
    hhmm = np.array([t[11:16] for t in ts])
    out_days, bins = [], {}
    for day in np.unique(days):
        m = days == day
        c = close[m]
        if len(c) < 60:
            continue
        r = np.diff(np.log(c))
        t = bns_jump_test(r)
        out_days.append({"date": day, "rv_annualized_vol": math.sqrt(252 * t["rv"]), "bv_annualized_vol": math.sqrt(252 * t["bv"]),
                         "jump_share": t["jump_share"], "jump_p_value": t["p_value"]})
        for h, x in zip(hhmm[m][1:], r):
            bins.setdefault(h, []).append(x * x)
    keys = sorted(bins)
    prof = np.array([np.mean(bins[k]) for k in keys])
    prof = prof / prof.sum()
    sp = np.genfromtxt(RAW / "spx_daily_ohlc.csv", delimiter=",", names=True)
    split = variance_split_overnight(sp["open"], sp["high"], sp["low"], sp["close"])
    good = sp["open"][1:] != sp["close"][:-1]
    on, day = split["overnight"][good], split["intraday"][good]
    return {"days": len(out_days), "per_day": out_days, "share_days_with_jump_5pct": float(np.mean([x["jump_p_value"] < 0.05 for x in out_days])),
            "mean_jump_share": float(np.mean([x["jump_share"] for x in out_days])),
            "time_of_day_profile_utc": dict(zip(keys, prof.round(4).tolist())),
            "share_variance_first_30min": float(prof[:6].sum()), "share_variance_last_30min": float(prof[-6:].sum()),
            "uniform_share_30min": 6 / len(keys),
            "overnight_share_of_daily_variance_spx": float(np.sum(on ** 2) / (np.sum(on ** 2) + np.sum(day ** 2))),
            "days_used_for_overnight": int(good.sum())}


def main():
    summary = {"term_structure": term_structure(), "vol_of_vol": vol_of_vol(), "skew": skew_index_and_bkm(), "garch_family": garch_family(), "intraday": intraday()}
    (OUT / "e19_vol_analytics_2.json").write_text(json.dumps(summary, indent=2, default=float))
    ts = summary["term_structure"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    d, v30, v3m = align(load_series("vix_daily"), load_series("vix3m_daily"))
    yrs = np.array([int(str(x)[:4]) + (int(str(x)[4:6]) - 1) / 12 for x in d])
    ax[0].plot(yrs, v30 / v3m, lw=0.6)
    ax[0].axhline(1, color="r", lw=0.8)
    ax[0].set_title("VIX / VIX3M (above 1: inverted)")
    load = np.array(ts["pca_daily_log_changes"]["loadings"])
    for j, lab in enumerate(("level", "slope", "curvature")):
        ax[1].plot(ts["pca_daily_log_changes"]["tenors"], load[:, j], "o-", label=f"{lab} {100 * ts['pca_daily_log_changes']['explained'][j]:.0f}%")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].legend(fontsize=8)
    ax[1].set_title("PCA of daily VIX term-structure moves")
    prof = summary["intraday"]["time_of_day_profile_utc"]
    ax[2].bar(range(len(prof)), list(prof.values()))
    ax[2].set_xticks(range(0, len(prof), 12), list(prof.keys())[::12])
    ax[2].set_title("SPX 5-min variance by time of day (UTC)")
    fig.tight_layout()
    fig.savefig(OUT / "e19_vol_analytics_2.png", dpi=130)
    small = {k: v for k, v in summary.items() if k != "intraday"}
    small["intraday"] = {k: v for k, v in summary["intraday"].items() if k not in ("per_day", "time_of_day_profile_utc")}
    print(json.dumps(small, indent=1, default=float))


if __name__ == "__main__":
    main()
