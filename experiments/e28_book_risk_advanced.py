import datetime as dt
import json
import math
import warnings
from pathlib import Path

import numpy as np

from edlab.data import align, load_series
from edlab.formulas.black import black_price
from edlab.market.chain import build_slice
from edlab.models.localvol import SliceSurface
from edlab.risk.backtest import basel_traffic_light, christoffersen, conditional_coverage, kupiec_pof, pla_test, rolling_hs_var
from edlab.risk.margin import portfolio_margin, reg_t_short_index_option, span_like
from edlab.risk.surface_risk import SurfaceBook, limit_utilization, pca_vol_scenarios
from edlab.analytics.termstructure import pca
from edlab.vol.smoothing import fit_svi_arbitrage_free
from edlab.vol.svi import fit_svi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
TODAY = dt.date(2026, 12, 14)
S0 = 6988.5
MULT = 100.0
CHAINS = (("spx_20261214_exp20270115.csv", dt.date(2027, 1, 15)), ("spx_20261214_exp20270319.csv", dt.date(2027, 3, 19)),
          ("spx_20261214_exp20270617.csv", dt.date(2027, 6, 17)), ("spx_20261214_exp20271217.csv", dt.date(2027, 12, 17)))
TENORS = np.array([9, 30, 91, 182]) / 365.0


def surface():
    sl = []
    for name, exp in CHAINS:
        s = build_slice(RAW / name, (exp - TODAY).days / 365.0, "SPX2", min_moneyness=0.6, max_moneyness=1.3)
        w = 1.0 / (2.0 * s.mid_vol * s.expiry * np.maximum(s.ask_vol - s.bid_vol, 0.002)) ** 2
        f = fit_svi(s.k, s.total_variance, weights=w)
        sl.append((s, fit_svi_arbitrage_free(s.k, s.total_variance, weights=w, x0=(f.a, f.b, f.rho, f.m, f.sigma))))
    return SliceSurface(S0, [s.expiry for s, _ in sl], [f for _, f in sl], [s.forward for s, _ in sl], [s.discount for s, _ in sl])


def build_book(surf):
    T = list(surf.times)
    legs = [(0.95, 0, "put", -300), (0.90, 1, "put", -400), (1.00, 1, "call", -150), (1.00, 1, "put", -150), (1.05, 1, "call", 200),
            (0.85, 2, "put", 250), (1.00, 2, "call", 300), (1.10, 2, "call", -200), (0.80, 3, "put", -200), (1.00, 3, "call", 150), (1.00, 3, "put", 150)]
    b = SurfaceBook(surf)
    for m, i, kind, q in legs:
        F = float(surf.forward(T[i]))
        b.add(round(m * F / 5) * 5, T[i], kind, q)
    g = b.shadow_greeks(1.0)
    b.stock = -g["delta"]
    return b, legs


def vix_history():
    names = ["vix9d_daily", "vix_daily", "vix3m_daily", "vix6m_daily"]
    al = align(*[load_series(n) for n in names])
    d = al[0]
    V = np.vstack([np.asarray(x, float) for x in al[1:]]).T / 100.0
    sd, sc = load_series("spx_daily_ohlc")
    smap = dict(zip(sd, sc))
    keep = [i for i in range(1, len(d)) if d[i] in smap and d[i - 1] in smap]
    ret = np.array([math.log(smap[d[i]] / smap[d[i - 1]]) for i in keep])
    dV = np.array([V[i] - V[i - 1] for i in keep])
    return np.array([d[i] for i in keep]), ret, dV, V[[i for i in keep]]


def tenor_interp(move):
    return lambda T: float(np.interp(T, TENORS, move))


def main():
    surf = surface()
    book, legs = build_book(surf)
    base = book.value()
    greeks = {f"R={R}": {k: MULT * v for k, v in book.shadow_greeks(R).items() if k in ("dollar_delta", "dollar_gamma_1pct")} for R in (0.0, 1.0, 1.5, 2.1)}
    vbe = {f"{T:.3f}y": MULT * v for T, v in book.vega_by_expiry().items()}
    nv, _ = book.normalized_vega(0.25)
    vbd = {k: MULT * v for k, v in book.vega_by_delta().items()}
    theta = MULT * (book.value(time_shift=1 / 365) - base)
    total_vega = sum(vbe.values())

    d, ret, dV, V = vix_history()
    p = pca(dV)
    sd_scores = np.sqrt(p["eigenvalues"])
    scen = {}
    for name, (ten, move) in pca_vol_scenarios(p["loadings"], sd_scores, TENORS, 2.0).items():
        scen[name] = {"vol_moves_pts_9d_30d_3m_6m": (100 * move).tolist(), "pnl_usd": MULT * book.scenario(0.0, tenor_interp(move))}
    parallel = {f"{s:+d} pt": MULT * book.scenario(0.0, lambda T, s=s: s / 100) for s in (-2, 2, 5)}

    sel = d >= 20110101
    hpl, rt_vega, rt_dgv, rt_term = [], [], [], []
    g1 = book.shadow_greeks(1.0)
    dv1 = (book.value(vol_shift=lambda o: 1e-4) - base) / 1e-4
    bucket_vega = {T: (book.value(vol_shift=lambda o, T=T: 1e-4 if o.expiry == T else 0.0) - base) / 1e-4 for T in surf.times}
    theta_day = book.value(time_shift=1 / 252) - base
    for r, mv in zip(ret, dV):
        f = tenor_interp(mv)
        hpl.append(MULT * book.scenario(r, f, R=1.0, time_shift=1 / 252))
        rt_vega.append(MULT * book.scenario(r, lambda T, x=mv[1]: x, R=1.0, time_shift=1 / 252))
        dS = S0 * (math.exp(r) - 1)
        rt_dgv.append(MULT * (g1["delta"] * dS + 0.5 * g1["gamma"] * dS * dS + dv1 * mv[1] + theta_day))
        rt_term.append(MULT * (g1["delta"] * dS + 0.5 * g1["gamma"] * dS * dS + sum(v * f(T) for T, v in bucket_vega.items()) + theta_day))
    hpl, rt_vega, rt_dgv, rt_term = map(np.array, (hpl, rt_vega, rt_dgv, rt_term))
    var_hs = rolling_hs_var(hpl, 250, 0.99)
    ok = np.isfinite(var_hs)
    hits = (hpl[ok] < -var_hs[ok]).astype(int)
    ewma = np.zeros(len(hpl))
    lam, s2 = 0.94, np.var(hpl[:250])
    for t in range(len(hpl)):
        ewma[t] = math.sqrt(s2)
        s2 = lam * s2 + (1 - lam) * hpl[t] ** 2
    var_par = 2.326 * ewma
    hits_par = (hpl[ok] < -var_par[ok]).astype(int)
    last250 = hits[-250:]
    years = np.array([int(str(x)[:4]) for x in d[ok]])
    by_year = {int(y): int(hits[years == y].sum()) for y in np.unique(years)}
    backtest = {"days": int(ok.sum()), "historical_simulation_99": {"exceptions": int(hits.sum()), "expected": 0.01 * ok.sum(),
                                                                     "kupiec": kupiec_pof(hits.sum(), len(hits), 0.99), "christoffersen": christoffersen(hits),
                                                                     "conditional_coverage_p": conditional_coverage(hits, 0.99)["p_value"],
                                                                     "last_250_days": {"exceptions": int(last250.sum()), "traffic_light": basel_traffic_light(last250.sum())},
                                                                     "exceptions_by_year": by_year},
                "parametric_ewma_normal_99": {"exceptions": int(hits_par.sum()), "kupiec": kupiec_pof(hits_par.sum(), len(hits_par), 0.99),
                                              "christoffersen": christoffersen(hits_par)}}
    worst = np.argsort(hpl)[:5]
    worst_days = [{"date": str(d[i]), "spx_return_pct": 100 * float(ret[i]), "vix_change_pts": 100 * float(dV[i][1]), "pnl_usd": float(hpl[i]),
                   "var_hs_usd": float(var_hs[i]) if np.isfinite(var_hs[i]) else None} for i in worst]

    pla = {"last_250_days": {"rtpl_parallel_vol_full_reval": pla_test(hpl[-250:], rt_vega[-250:]), "rtpl_delta_gamma_vega": pla_test(hpl[-250:], rt_dgv[-250:]),
                             "rtpl_bucketed_vega_taylor": pla_test(hpl[-250:], rt_term[-250:])}}
    zones = {"parallel": [], "taylor": [], "bucketed": []}
    for s in range(0, len(hpl) - 250, 63):
        zones["parallel"].append(pla_test(hpl[s:s + 250], rt_vega[s:s + 250])["zone"])
        zones["taylor"].append(pla_test(hpl[s:s + 250], rt_dgv[s:s + 250])["zone"])
        zones["bucketed"].append(pla_test(hpl[s:s + 250], rt_term[s:s + 250])["zone"])
    pla["rolling_windows_quarterly_step"] = {k: {z: v.count(z) for z in ("green", "amber", "red")} for k, v in zones.items()}

    def val(ds, dv):
        return MULT * book.value(ds, 1.0, lambda o: dv)
    pm, _ = portfolio_margin(val, -0.08, 0.06, 10, (0.0,))
    pm_vol, _ = portfolio_margin(val, -0.08, 0.06, 10, (-0.03, 0.0, 0.05))
    span, _ = span_like(val, 0.06, 0.03)
    regt = 0.0
    vols = book.vols()
    for o, v in zip(book.options, vols):
        if o.quantity < 0:
            prem = float(black_price(float(surf.forward(o.expiry)), o.strike, o.expiry, v, float(surf.discount(o.expiry)), o.kind))
            regt += abs(o.quantity) * reg_t_short_index_option(prem, S0, o.strike, o.kind)
    T1 = surf.times[1]
    K25 = round(0.94 * float(surf.forward(T1)) / 5) * 5
    single = SurfaceBook(surf).add(K25, T1, "put", -1)
    v1 = float(single.vols()[0])
    prem = float(black_price(float(surf.forward(T1)), K25, T1, v1, float(surf.discount(T1)), "put"))

    def sval(ds, dv):
        return MULT * single.value(ds, 1.0, lambda o: dv)
    single_margin = {"strike": K25, "premium_usd": MULT * prem, "reg_t": reg_t_short_index_option(prem, S0, K25, "put"),
                     "portfolio_margin": portfolio_margin(sval)[0], "portfolio_margin_with_vol": portfolio_margin(sval, vol_moves=(-0.03, 0.0, 0.05))[0],
                     "span_like": span_like(sval, 0.06, 0.03)[0]}
    limits = {"vega_total": 2_000_000, "gamma_1pct": 500_000}
    expo = {"vega_total": total_vega, "gamma_1pct": greeks["R=1.0"]["dollar_gamma_1pct"]}
    res = {"book_legs": [{"moneyness": m, "expiry_index": i, "kind": k, "contracts": q} for m, i, k, q in legs], "book_value_usd": MULT * base,
           "stock_hedge_units": book.stock * MULT, "shadow_greeks_usd": greeks, "theta_per_day_usd": theta,
           "vega_by_expiry_usd_per_pt": vbe, "total_vega_usd_per_pt": total_vega, "normalized_vega_3m_usd_per_pt": MULT * nv, "vega_by_delta_usd_per_pt": vbd,
           "pca": {"explained": p["explained"].tolist(), "loadings": p["loadings"].tolist(), "daily_sd_scores_pts": (100 * sd_scores).tolist()},
           "pca_scenarios_2sd": scen, "parallel_scenarios": parallel, "var_backtest": backtest, "worst_days": worst_days, "pla": pla,
           "margin_book": {"reg_t_strategy_sum_of_shorts": regt, "portfolio_margin": pm, "portfolio_margin_with_vol": pm_vol, "span_like": span},
           "margin_single_short_put": single_margin, "limit_utilization": limit_utilization(expo, limits),
           "hpl_stats": {"mean": float(hpl.mean()), "sd": float(hpl.std()), "skew": float(((hpl - hpl.mean()) ** 3).mean() / hpl.std() ** 3)}}
    (OUT / "e28_book_risk_advanced.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1)[:15000])


if __name__ == "__main__":
    main()
