import math

import numpy as np


def pv_dividends(div_times, amounts, curve_df, horizon):
    t = np.asarray(div_times, dtype=float)
    a = np.asarray(amounts, dtype=float)
    m = (t > 0) & (t <= horizon)
    return float(np.sum(a[m] * curve_df(t[m])))


def forward_discrete(spot, T, rate, div_times, amounts):
    df = lambda t: np.exp(-rate * np.asarray(t))
    return (spot - pv_dividends(div_times, amounts, df, T)) * math.exp(rate * T)


def implied_yield_from_discrete(spot, T, rate, div_times, amounts):
    F = forward_discrete(spot, T, rate, div_times, amounts)
    return rate - math.log(F / spot) / T


def trailing_yield(dates, prices, div_dates, amounts, window_days=365):
    d = np.asarray(dates)
    p = np.asarray(prices, float)
    dd = np.asarray(div_dates)
    a = np.asarray(amounts, float)
    out = np.full(len(d), np.nan)
    import datetime as dt
    to = lambda x: dt.date(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:8]))
    dd_dates = np.array([to(x).toordinal() for x in dd])
    for i, x in enumerate(d):
        o = to(x).toordinal()
        m = (dd_dates > o - window_days) & (dd_dates <= o)
        out[i] = a[m].sum() / p[i]
    return out


def project_dividends(last_dates, last_amounts, start_ordinal, horizon_years, growth=0.0, per_year=4):
    import datetime as dt
    last = np.asarray(last_dates)[-per_year:]
    amt = np.asarray(last_amounts, float)[-per_year:]
    out_t, out_a = [], []
    for k in range(1, int(math.ceil(horizon_years)) + 2):
        for d, a in zip(last, amt):
            dd = dt.date(int(str(d)[:4]) + k, int(str(d)[4:6]), min(int(str(d)[6:8]), 28)).toordinal()
            t = (dd - start_ordinal) / 365.0
            if 0 < t <= horizon_years:
                out_t.append(t)
                out_a.append(a * (1 + growth) ** k)
    order = np.argsort(out_t)
    return np.array(out_t)[order], np.array(out_a)[order]


def implied_borrow(spot, forward, T, rate, dividend_yield):
    return rate - dividend_yield - math.log(forward / spot) / T
