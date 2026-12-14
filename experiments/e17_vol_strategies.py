import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.formulas.black import black_price, bsm_price
from edlab.hedging.dynamic import gamma_scalp
from edlab.market.chain import build_slice
from edlab.strategies.backtest import deflated_sharpe, performance, probabilistic_sharpe
from edlab.strategies.structures import (butterfly, calendar, iron_condor, ratio_spread, risk_reversal, seagull, straddle,
                                         strangle)
from edlab.strategies.variance import vix_style_variance
from edlab.vol.svi import fit_svi

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
CHAINS = (("spx_20261214_exp20270115.csv", 32, "15 Jan 2027"), ("spx_20261214_exp20270319.csv", 95, "19 Mar 2027"),
          ("spx_20261214_exp20270617.csv", 185, "17 Jun 2027"), ("spx_20261214_exp20271217.csv", 368, "17 Dec 2027"))
VIX_CLOSE_20261214 = 24.61


def variance_strikes():
    rows = []
    for name, days, label in CHAINS:
        T = days / 365.0
        s = build_slice(RAW / name, T, "SPX2", min_moneyness=0.3, max_moneyness=1.6, max_rel_spread=2.0)
        calls = black_price(s.forward, s.strikes, T, s.mid_vol, s.discount, "call")
        puts = black_price(s.forward, s.strikes, T, s.mid_vol, s.discount, "put")
        var = vix_style_variance(s.strikes, calls, puts, s.forward, T, s.rate)
        rows.append({"expiry": label, "days": days, "strikes_used": int(len(s.strikes)), "range": [float(s.strikes.min() / s.forward), float(s.strikes.max() / s.forward)],
                     "variance_swap_vol": math.sqrt(var), "atm_vol": s.atm_vol(), "spread_vol_pts": 100 * (math.sqrt(var) - s.atm_vol())})
    return {"vix_close": VIX_CLOSE_20261214, "rows": rows}


def structures_sheet():
    fits = {}
    for name, days, label in CHAINS[1:3]:
        T = days / 365.0
        s = build_slice(RAW / name, T, "SPX2")
        w = np.maximum(s.ask_vol - s.bid_vol, 0.002)
        fits[T] = (fit_svi(s.k, s.total_variance, weights=1.0 / (2 * s.mid_vol * T * w) ** 2), s.forward, s.rate)
    (T1, (svi1, F1, r1)), (T2, (svi2, F2, r2)) = sorted(fits.items())
    S0 = F1 * math.exp(-r1 * T1)
    q = r1 - math.log(F1 / S0) / T1

    def vol(K, T):
        svi, F, _ = fits[min(fits, key=lambda x: abs(x - T))]
        return float(svi.implied_vol(math.log(K / F), T))

    K = lambda m: round(m * S0 / 25) * 25
    book = [straddle(K(1.0), T1), strangle(K(0.9), K(1.1), T1), risk_reversal(K(0.9), K(1.1), T1), butterfly(K(0.95), K(1.0), K(1.05), T1),
            iron_condor(K(0.85), K(0.9), K(1.1), K(1.15), T1), calendar(K(1.0), T1, T2), ratio_spread(K(0.95), K(0.85), T1),
            seagull(K(0.8), K(0.95), K(1.08), T1)]
    rows = []
    for st in book:
        g = st.greeks(S0, r1, q, vol)
        rows.append({"structure": st.name, "legs": [(l.kind, l.strike, round(l.expiry, 3), l.quantity) for l in st.legs],
                     "price_usd": 100 * st.value(S0, r1, q, vol), "delta_usd_per_1pct": 100 * g["delta"] * S0 * 0.01,
                     "gamma_usd_per_1pct": 100 * 0.5 * g["gamma"] * (S0 * 0.01) ** 2, "vega_usd_per_vol_pt": g["vega"],
                     "theta_usd_per_day": 100 * g["theta"] / 365.0})
    return {"spot": S0, "rate": r1, "rows": rows}


def history():
    spx = np.genfromtxt(RAW / "spx_daily_ohlc.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vix = np.genfromtxt(RAW / "vix_daily.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vmap = dict(zip(vix["date"], vix["close"]))
    keep = np.array([d in vmap for d in spx["date"]])
    spx = spx[keep]
    return spx["date"], spx["close"], np.array([vmap[d] for d in spx["date"]]) / 100.0


def backtests(dates, closes, vix, offset=0, skew=-0.89, atm_over_vix=0.83):
    rows = []
    for start in range(offset, len(closes) - 21, 21):
        c = closes[start:start + 22]
        v0 = vix[start]
        rv = math.sqrt(252 / 21 * np.sum(np.diff(np.log(c)) ** 2))
        var_pnl = (v0 ** 2 - rv ** 2) / (2 * v0)
        straddle_ret = -gamma_scalp(c, c[0], 21 / 252, v0)["pnl"] / c[0]
        K = 0.9 * c[0]
        put_vol = atm_over_vix * v0 - skew * 0.10536
        prem = float(bsm_price(c[0], K, 21 / 252, 0.0, put_vol, 0.0, "put"))
        tail_ret = (max(K - c[-1], 0.0) - prem) / c[0]
        rows.append({"start": int(dates[start]), "vix": v0, "realized": rv, "short_var_vol_pts": 100 * var_pnl,
                     "short_straddle_ret": straddle_ret, "tail_hedge_ret": tail_ret})
    return rows


def main():
    summary = {"variance_swaps_vs_vix": variance_strikes(), "structures_march_2027": structures_sheet()}
    dates, closes, vix = history()
    rows = backtests(dates, closes, vix)
    sv = np.array([r["short_var_vol_pts"] for r in rows])
    st = np.array([r["short_straddle_ret"] for r in rows])
    th = np.array([r["tail_hedge_ret"] for r in rows])
    var_ret = sv / 100 * 0.10
    combo = var_ret + th
    order = np.argsort(sv)
    summary["short_variance_swap_vega_notional"] = {
        "months": len(sv), "mean_vol_pts_per_month": float(sv.mean()), "median": float(np.median(sv)), "hit_rate": float((sv > 0).mean()),
        "worst_months": [{"start": rows[i]["start"], "vol_pts": float(sv[i]), "vix": rows[i]["vix"], "realized": rows[i]["realized"]} for i in order[:4]],
        "share_of_total_profit_lost_in_worst_5_months": float(-np.sort(sv)[:5].sum() / sv[sv > 0].sum()),
        "performance_at_10pct_vega_per_unit_capital": performance(var_ret)}
    summary["short_straddle_delta_hedged"] = performance(st)
    summary["tail_hedge_long_1m_90pct_put"] = {**performance(th), "annual_cost_pct_of_notional": float(-12 * np.median(th) * 100),
                                              "mean_annual_return_pct": float(12 * th.mean() * 100),
                                              "best_months": [{"start": rows[i]["start"], "ret_pct": float(100 * th[i])} for i in np.argsort(th)[-3:][::-1]]}
    summary["short_var_plus_tail_hedge"] = performance(combo)
    sharpes = []
    for off in range(10):
        rr = backtests(dates, closes, vix, offset=off)
        x = np.array([r["short_var_vol_pts"] for r in rr]) / 100 * 0.10
        sharpes.append(x.mean() / x.std(ddof=1))
    summary["backtest_hygiene"] = {"variants_tried": 10, "monthly_sharpe_by_start_offset": sharpes,
                                   "psr_vs_zero": probabilistic_sharpe(var_ret),
                                   "deflated_sharpe_10_trials": deflated_sharpe(var_ret, 10, float(np.var(sharpes))),
                                   "deflated_sharpe_100_trials_same_dispersion": deflated_sharpe(var_ret, 100, float(np.var(sharpes))),
                                   "skew": performance(var_ret)["skew"], "excess_kurtosis": performance(var_ret)["excess_kurtosis"]}
    (OUT / "e17_vol_strategies.json").write_text(json.dumps(summary, indent=2, default=float))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    yrs = 2004 + np.arange(len(sv)) / 12
    ax[0].plot(yrs, np.cumsum(sv), label="short 1M variance swap (vol pts, cumulative)")
    ax[0].set_title("Short variance at the VIX, monthly, 2004-2026")
    ax[0].set_ylabel("cumulative vol points")
    ax[0].legend(fontsize=8)
    ax[1].semilogy(yrs, np.cumprod(1 + var_ret), label="short variance")
    ax[1].semilogy(yrs, np.cumprod(1 + combo), label="short variance + 90% put each month")
    ax[1].semilogy(yrs, np.cumprod(1 + th), label="90% put each month alone")
    ax[1].set_title("Growth of $1 (vega notional 10% of capital)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e17_vol_strategies.png", dpi=130)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
