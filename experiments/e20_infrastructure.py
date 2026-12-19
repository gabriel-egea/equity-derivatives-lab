import csv
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

from edlab.data import RAW, load_dividends, load_series
from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.market.calendar import VarianceClock, business_days, monthly_expiry, year_fraction
from edlab.market.curves import DiscountCurve
from edlab.market.dividends import trailing_yield
from edlab.market.pipeline import clean_quotes
from edlab.methods.pde import black_scholes_pde

OUT = Path(__file__).resolve().parents[1] / "results"
to_date = lambda x: dt.date(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:8]))
SOFR = 0.0391


def calendar_check():
    d, _ = load_series("spx_daily_ohlc")
    data = {to_date(x) for x in d}
    cal = set(business_days(min(data), max(data)))
    missing = sorted(cal - data)
    extra = sorted(data - cal)
    exp = {f"{y}-{m:02d}": str(monthly_expiry(y, m)) for y, m in ((2027, 1), (2027, 3), (2027, 6), (2027, 12))}
    return {"data_days": len(data), "calendar_days": len(cal), "calendar_days_missing_from_data": [str(x) for x in missing],
            "data_days_not_in_calendar": [str(x) for x in extra], "monthly_expiries_2027": exp}


def weekend_effect():
    d, c = load_series("spx_daily_ohlc")
    dates = [to_date(x) for x in d]
    r = np.diff(np.log(c))
    gap = np.array([(b - a).days for a, b in zip(dates[:-1], dates[1:])])
    var1 = np.mean(r[gap == 1] ** 2)
    out = {"one_day_gap_daily_vol_pct": 100 * math.sqrt(252 * var1)}
    for g in (3, 4):
        v = np.mean(r[gap == g] ** 2)
        out[f"{g}_day_gap_variance_ratio"] = float(v / var1)
        out[f"{g}_day_gap_count"] = int((gap == g).sum())
    w = (out["3_day_gap_variance_ratio"] - 1.0) / 2.0
    out["implied_weight_per_non_trading_day"] = float(w)
    return out


def clock_effects(weight):
    fri, mon = dt.date(2026, 12, 18), dt.date(2026, 12, 21)
    t_cal = year_fraction(fri, mon)
    rows = []
    for label, clock in (("calendar time", None), ("business days only", VarianceClock(0.0)), (f"measured weekend weight {weight:.2f}", VarianceClock(weight))):
        tau = t_cal if clock is None else clock.variance_time(fri, mon)
        rows.append({"clock": label, "variance_time_years": tau})
    S, K, vol, r = 6800.0, 6800.0, 0.20, 0.04
    exp = dt.date(2026, 12, 24)
    T = year_fraction(fri, exp)
    W = vol * vol * T
    friday = float(bsm_price(S, K, T, r, vol)) + float(bsm_price(S, K, T, r, vol, 0.0, "put"))
    prices = {}
    for label, clock in (("calendar", None), ("business days only", VarianceClock(0.0)), ("measured weekend weight", VarianceClock(weight))):
        frac = (T - t_cal) / T if clock is None else clock.variance_time(mon, exp) / clock.variance_time(fri, exp)
        tau = T - t_cal
        v_mon = math.sqrt(W * frac / tau)
        monday = float(bsm_price(S, K, tau, r, v_mon)) + float(bsm_price(S, K, tau, r, v_mon, 0.0, "put"))
        prices[label] = {"share_of_variance_left_on_monday": frac, "friday_straddle": friday, "monday_straddle_same_spot": monday,
                         "weekend_decay": friday - monday, "monday_quoted_calendar_vol": v_mon}
    return {"weekend_variance_time": rows, "atm_straddle_half_one_week_spx": prices}


def curve_from_parity():
    e16 = json.loads((OUT / "e16_spx_surface.json").read_text())["term_structure"]
    T = np.array([x["years"] for x in e16])
    df = np.exp(-np.array([x["implied_rate"] for x in e16]) * T)
    c = DiscountCurve(T, df)
    grid = [0.1, 0.25, 0.5, 0.75, 1.0]
    return {"pillars": [{"years": float(t), "discount": float(x), "zero_rate": float(-math.log(x) / t)} for t, x in zip(T, df)],
            "zero_rates_on_grid": {str(g): float(c.zero_rate(g)) for g in grid},
            "forward_rates": [{"from": float(a), "to": float(b), "rate": c.forward_rate(a, b)} for a, b in zip(T[:-1], T[1:])],
            "spread_to_sofr_bp_1y": float(1e4 * (c.zero_rate(1.0) - SOFR))}


def dividends():
    d, px = load_series("spy_daily")
    dd, amt = load_dividends("spy")
    ty = trailing_yield(d, px, dd, amt)
    i = int(np.searchsorted(d, 20261214))
    last4 = amt[dd <= 20261214][-4:]
    months = {}
    for x, a in zip(dd, amt):
        months.setdefault(int(str(x)[4:6]), []).append(a)
    e16 = json.loads((OUT / "e16_spx_surface.json").read_text())["spot_free_forward_carry"]
    return {"spy_price_20261214": float(px[i]), "spy_trailing_12m_dividends": float(last4.sum()), "spy_trailing_yield": float(ty[i]),
            "spy_ex_dates_last_year": [int(x) for x in dd[(dd > 20251214) & (dd <= 20261214)]],
            "spy_yield_range_2004_2026": [float(np.nanmin(ty[252:])), float(np.nanmax(ty[252:]))],
            "option_implied_forward_dividend_yields_spx": e16, "spy_expense_ratio_note": "SPY pays index dividends minus about 0.09% of fees"}


def pipeline_report():
    out = {}
    for name in ("spx_20261214_exp20270115.csv", "spx_20261214_exp20270319.csv", "spx_20261214_exp20270617.csv", "spx_20261214_exp20271217.csv"):
        rows = [r for r in csv.DictReader(open(RAW / name)) if r["contract"].startswith("SPX2")]
        _, rep = clean_quotes(rows, stale_before=dt.date(2026, 12, 7))
        out[name] = {"quotes": len(rows), **rep}
    return out


def borrow():
    S, K, T, r, vol = 100.0, 100.0, 0.5, 0.045, 0.30
    rows = []
    for b in (0.0, 0.05, 0.20, 0.50):
        q = 0.0 + b
        eu_c = float(bsm_price(S, K, T, r, vol, q))
        eu_p = float(bsm_price(S, K, T, r, vol, q, "put"))
        am_c = black_scholes_pde(S, K, T, r, vol, q, "call", american=True).price
        am_p = black_scholes_pde(S, K, T, r, vol, q, "put", american=True).price
        rows.append({"borrow_rate": b, "forward": S * math.exp((r - q) * T), "european_call": eu_c, "american_call": am_c,
                     "call_early_exercise_premium": am_c - eu_c, "european_put": eu_p, "american_put": am_p, "put_early_exercise_premium": am_p - eu_p,
                     "parity_c_minus_p": eu_c - eu_p})
    return rows


def main():
    cal = calendar_check()
    we = weekend_effect()
    summary = {"calendar_vs_spx_history": cal, "weekend_effect": we, "variance_clock": clock_effects(we["implied_weight_per_non_trading_day"]),
               "discount_curve_from_parity": curve_from_parity(), "dividends": dividends(), "chain_cleaning": pipeline_report(),
               "hard_to_borrow": borrow()}
    (OUT / "e20_infrastructure.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
