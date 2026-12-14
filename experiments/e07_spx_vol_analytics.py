import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.analytics.realized import (TRADING_DAYS, close_to_close, ewma_variance, fit_garch11, fit_har,
                                      forward_realized_variance, garman_klass_daily, mincer_zarnowitz, parkinson_daily,
                                      rogers_satchell_daily, rolling_vol, yang_zhang)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
H = 21


def load():
    spx = np.genfromtxt(RAW / "spx_daily_ohlc.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vix = np.genfromtxt(RAW / "vix_daily.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vmap = dict(zip(vix["date"], vix["close"]))
    vix_aligned = np.array([vmap.get(d, np.nan) for d in spx["date"]], dtype=float)
    return spx["date"], spx["open"], spx["high"], spx["low"], spx["close"], vix_aligned


def main():
    dates, o, h, l, c, vix = load()
    years = dates // 10000
    r = np.concatenate([[np.nan], np.diff(np.log(c))])
    stale_open = np.concatenate([[False], np.isclose(o[1:], c[:-1])])
    stale_by_year = {int(y): float(stale_open[years == y].mean()) for y in np.unique(years)}
    good = years >= min(y for y, s in stale_by_year.items() if s < 0.2)
    start = int(dates[good][0])

    est = {
        "close-to-close": close_to_close(c, H),
        "Parkinson": rolling_vol(parkinson_daily(h, l), H),
        "Garman-Klass": rolling_vol(garman_klass_daily(o, h, l, c), H),
        "Rogers-Satchell": rolling_vol(rogers_satchell_daily(o, h, l, c), H),
        "Yang-Zhang": yang_zhang(o, h, l, c, H),
    }
    sel = good & np.all([np.isfinite(v) for v in est.values()], axis=0)
    cc_sel = est["close-to-close"][sel]
    estimators = {}
    for name, v in est.items():
        x = v[sel]
        estimators[name] = {"mean_vol": float(np.mean(x)), "ratio_to_close_to_close": float(np.mean(x) / np.mean(cc_sel)),
                            "day_to_day_noise": float(np.std(np.diff(np.log(x)))),
                            "corr_with_next_21d_realized": float(np.corrcoef(x[:-H], np.sqrt(TRADING_DAYS * forward_realized_variance(np.nan_to_num(r[sel]), H)[:-H]))[0, 1])}

    cone = {}
    for n in (10, 21, 63, 126, 252):
        v = close_to_close(c, n)
        v = v[np.isfinite(v)]
        cone[n] = {"p5": float(np.percentile(v, 5)), "p25": float(np.percentile(v, 25)), "p50": float(np.median(v)),
                   "p75": float(np.percentile(v, 75)), "p95": float(np.percentile(v, 95)), "today": float(v[-1])}

    r0 = np.nan_to_num(r)
    fwd_rv = np.sqrt(TRADING_DAYS * forward_realized_variance(r0, H))
    vv = vix / 100.0
    ok = np.isfinite(fwd_rv) & np.isfinite(vv)
    spread = vv[ok] - fwd_rv[ok]
    var_spread = vv[ok] ** 2 - fwd_rv[ok] ** 2
    by_year = {}
    for y in np.unique(years[ok]):
        m = years[ok] == y
        by_year[int(y)] = {"vix": float(100 * vv[ok][m].mean()), "realized_next_21d": float(100 * fwd_rv[ok][m].mean()),
                           "premium_vol_pts": float(100 * spread[m].mean())}
    worst = np.argsort(spread)[:5]
    vrp = {
        "days": int(ok.sum()),
        "mean_vix": float(100 * vv[ok].mean()),
        "mean_realized_next_21d": float(100 * fwd_rv[ok].mean()),
        "mean_premium_vol_pts": float(100 * spread.mean()),
        "median_premium_vol_pts": float(100 * np.median(spread)),
        "share_vix_above_realized": float((spread > 0).mean()),
        "mean_variance_premium": float(var_spread.mean()),
        "worst_days": [{"date": int(dates[ok][i]), "vix": float(100 * vv[ok][i]), "realized_next_21d": float(100 * fwd_rv[ok][i])} for i in worst],
        "by_year": by_year,
    }

    split = dates < 20160101
    rr = np.nan_to_num(r)
    target = forward_realized_variance(r0, H)
    garch = fit_garch11(rr[1:][split[1:]])
    h_filt = np.concatenate([[np.nan, np.nan], garch.filter(rr[1:])[1:]])
    garch_fc = np.array([garch.forecast_average_variance(hv, H) if np.isfinite(hv) else np.nan for hv in h_filt])
    rv_daily = parkinson_daily(h, l)
    rv_daily[~good] = r[~good] ** 2
    har = fit_har(np.nan_to_num(rv_daily)[split], horizon=H)
    d_, w_, m_ = rv_daily, np.convolve(rv_daily, np.ones(5) / 5)[:rv_daily.size], np.convolve(rv_daily, np.ones(22) / 22)[:rv_daily.size]
    har_fc = har.predict(d_, w_, m_)
    ew = np.concatenate([[np.nan], ewma_variance(rr[1:], 0.94)])
    hist = np.concatenate([np.full(H, np.nan), (close_to_close(c, H) ** 2 / TRADING_DAYS)[H:]])
    test = ~split
    forecasts = {"VIX squared": (vix / 100.0) ** 2 / TRADING_DAYS, "trailing 21d realized": hist, "EWMA 0.94": ew,
                 "GARCH(1,1)": garch_fc, "HAR (Parkinson inputs)": har_fc}
    horse = {}
    for name, f in forecasts.items():
        mz = mincer_zarnowitz(f[test], target[test])
        mz.pop("rmse")
        fv, tv = np.sqrt(TRADING_DAYS * f[test]), np.sqrt(TRADING_DAYS * target[test])
        ok2 = np.isfinite(fv) & np.isfinite(tv)
        mz["mean_abs_error_vol_pts"] = float(100 * np.mean(np.abs(fv[ok2] - tv[ok2])))
        mz["mean_bias_vol_pts"] = float(100 * np.mean(fv[ok2] - tv[ok2]))
        horse[name] = mz

    today = {"date": int(dates[-1]), "spx_close": float(c[-1]), "vix": float(vix[-1]),
             "realized_21d_close_to_close": float(100 * est["close-to-close"][-1]),
             "realized_21d_yang_zhang": float(100 * est["Yang-Zhang"][-1]),
             "garch_forecast_next_21d": float(100 * np.sqrt(TRADING_DAYS * garch.forecast_average_variance(garch.omega + garch.alpha * rr[-1] ** 2 + garch.beta * h_filt[-1], H))),
             "garch_long_run_vol": float(100 * np.sqrt(TRADING_DAYS * garch.long_run_variance)),
             "garch_params": {"omega": garch.omega, "alpha": garch.alpha, "beta": garch.beta},
             "har_params": {"intercept": har.intercept, "daily": har.daily, "weekly": har.weekly, "monthly": har.monthly}}

    summary = {"sample_start_for_ohlc_estimators": start, "share_open_equal_previous_close_by_year": stale_by_year,
               "estimators_21d": estimators, "vol_cone_close_to_close": cone, "variance_risk_premium": vrp,
               "forecast_horse_race_2016_2026": horse, "today": today}
    OUT.mkdir(exist_ok=True)
    (OUT / "e07_spx_vol_analytics.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    t = np.array([np.datetime64(f"{d // 10000}-{d // 100 % 100:02d}-{d % 100:02d}") for d in dates])
    axes[0].plot(t, 100 * vv, lw=0.6, label="VIX (implied, 30 days)")
    axes[0].plot(t, 100 * fwd_rv, lw=0.6, label="realized over the next 21 trading days")
    axes[0].set_ylabel("vol (%)")
    axes[0].set_title("S&P 500: implied vs subsequently realized volatility")
    axes[0].legend(fontsize=8)
    ns = list(cone)
    for p, ls in (("p5", ":"), ("p25", "--"), ("p50", "-"), ("p75", "--"), ("p95", ":")):
        axes[1].plot(ns, [100 * cone[n][p] for n in ns], ls=ls, color="grey", label=p)
    axes[1].plot(ns, [100 * cone[n]["today"] for n in ns], "o-", color="red", label="14 Dec 2026")
    axes[1].set_xscale("log")
    axes[1].set_xticks(ns)
    axes[1].set_xticklabels([str(n) for n in ns])
    axes[1].set_xlabel("window (trading days)")
    axes[1].set_title("Volatility cone, close-to-close, 2004-2026")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "e07_spx_vol_analytics.png", dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if k != "share_open_equal_previous_close_by_year"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
