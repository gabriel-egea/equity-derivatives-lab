import datetime as dt
import math

import numpy as np
import pytest

from edlab.market.calendar import (CONTRACTS, VarianceClock, business_days, count_business_days, easter, is_business_day,
                                   monthly_expiry, nyse_holidays, year_fraction)
from edlab.market.curves import DiscountCurve, bootstrap_ois, par_swap_rate
from edlab.market.dividends import forward_discrete, implied_borrow, implied_yield_from_discrete, project_dividends, trailing_yield
from edlab.market.pipeline import chain_from_yfinance, clean_quotes, microprice, snapshot_path


def test_easter_and_holidays():
    assert easter(2024) == dt.date(2024, 3, 31) and easter(2025) == dt.date(2025, 4, 20) and easter(2027) == dt.date(2027, 3, 28)
    h = nyse_holidays(2027)
    assert dt.date(2027, 3, 26) in h
    assert dt.date(2027, 6, 18) in h
    assert dt.date(2027, 12, 24) in h
    assert dt.date(2027, 7, 5) in h
    assert all(d.weekday() < 5 for d in h)
    assert dt.date(2021, 12, 31) not in nyse_holidays(2021)
    assert dt.date(2021, 6, 18) not in nyse_holidays(2021)


def test_trading_day_counts_and_expiries():
    assert len(business_days(dt.date(2023, 1, 1), dt.date(2023, 12, 31))) == 250
    assert len(business_days(dt.date(2024, 1, 1), dt.date(2024, 12, 31))) == 252
    assert monthly_expiry(2027, 6) == dt.date(2027, 6, 17)
    assert monthly_expiry(2027, 3) == dt.date(2027, 3, 19)
    assert monthly_expiry(2027, 1) == dt.date(2027, 1, 15)
    assert not is_business_day(dt.date(2026, 12, 25))
    assert count_business_days(dt.date(2026, 12, 18), dt.date(2026, 12, 21)) == 1


def test_year_fractions():
    a, b = dt.date(2026, 1, 31), dt.date(2026, 7, 31)
    assert year_fraction(a, b) == pytest.approx(181 / 365)
    assert year_fraction(a, b, "ACT/360") == pytest.approx(181 / 360)
    assert year_fraction(a, b, "30/360") == pytest.approx(0.5)
    assert year_fraction(dt.date(2024, 1, 1), dt.date(2025, 1, 1), "BUS/252") == pytest.approx(252 / 252)
    with pytest.raises(ValueError):
        year_fraction(a, b, "XYZ")


def test_variance_clock():
    fri, mon = dt.date(2026, 12, 18), dt.date(2026, 12, 21)
    assert VarianceClock(0.0).variance_time(fri, mon) == pytest.approx(1 / 252)
    assert VarianceClock(0.1).variance_time(fri, mon) == pytest.approx(1.2 / 252)
    ev = VarianceClock(0.0, ((mon, 3.0),))
    assert ev.variance_time(fri, mon) == pytest.approx(4 / 252)
    v = VarianceClock(0.0).vol_conversion(0.2, fri, mon)
    assert v == pytest.approx(0.2 * math.sqrt((3 / 365) / (1 / 252)))
    assert CONTRACTS["SPX"].multiplier == 100 and CONTRACTS["SPX"].settlement == "cash"


def test_curve_bootstrap_round_trip():
    deps = [(0.25, 0.045), (0.5, 0.044)]
    swaps = [(1.0, 0.042), (2.0, 0.040), (5.0, 0.038), (10.0, 0.039)]
    c = bootstrap_ois(deps, swaps)
    for T, r in swaps:
        assert par_swap_rate(c, T) == pytest.approx(r, abs=1e-10)
    assert float(c.df(0.25)) == pytest.approx(1 / (1 + 0.045 * 0.25))
    flat = DiscountCurve(np.array([1.0, 2.0]), np.exp(-0.03 * np.array([1.0, 2.0])))
    assert float(flat.zero_rate(1.5)) == pytest.approx(0.03)
    assert flat.forward_rate(1.0, 2.0) == pytest.approx(0.03)
    assert float(flat.df(5.0)) == pytest.approx(math.exp(-0.15))


def test_dividends():
    F = forward_discrete(100.0, 1.0, 0.05, [0.25, 0.75], [1.0, 1.0])
    assert F == pytest.approx((100 - math.exp(-0.0125) - math.exp(-0.0375)) * math.exp(0.05))
    q = implied_yield_from_discrete(100.0, 1.0, 0.05, [0.25, 0.75], [1.0, 1.0])
    assert q == pytest.approx(0.02, abs=0.001)
    assert implied_borrow(100.0, 100.0 * math.exp((0.05 - 0.01 - 0.03) * 0.5), 0.5, 0.05, 0.01) == pytest.approx(0.03)
    y = trailing_yield([20260101, 20261231], [100.0, 100.0], [20260315, 20260615, 20260915, 20261215], [0.5, 0.5, 0.5, 0.5])
    assert y[-1] == pytest.approx(0.02) and y[0] == 0.0
    t, a = project_dividends([20260315, 20260615, 20260915, 20261215], [0.5, 0.5, 0.5, 0.6], dt.date(2026, 12, 19).toordinal(), 1.0, growth=0.1)
    assert len(t) == 4 and np.all(np.diff(t) > 0) and a[-1] == pytest.approx(0.66)


def rows():
    return [{"contract": "A", "kind": "C", "strike": "100", "bid": "5", "ask": "5.2", "last_trade": "12/14/2026 3:59PM"},
            {"contract": "B", "kind": "P", "strike": "100", "bid": "4", "ask": "4.2", "last_trade": "12/14/2026 3:59PM"},
            {"contract": "C", "kind": "C", "strike": "110", "bid": "0", "ask": "0.1", "last_trade": ""},
            {"contract": "D", "kind": "C", "strike": "120", "bid": "2", "ask": "1", "last_trade": ""},
            {"contract": "E", "kind": "C", "strike": "130", "bid": "0.1", "ask": "1", "last_trade": ""},
            {"contract": "F", "kind": "C", "strike": "90", "bid": "30", "ask": "30.4", "last_trade": "8/01/2026 1:00PM"},
            {"contract": "G", "kind": "P", "strike": "90", "bid": "1", "ask": "1.1", "last_trade": "12/14/2026 3:59PM"}]


def test_clean_quotes_report():
    out, rep = clean_quotes(rows(), stale_before=dt.date(2026, 12, 1))
    assert rep == {"zero_bid": 1, "crossed": 1, "wide": 1, "stale": 1, "parity_outlier": 0, "kept": 3}
    out, rep = clean_quotes(rows(), forward=101.0, discount=1.0)
    assert rep["parity_outlier"] == 2 and all(float(r["strike"]) != 90 for r in out)


def test_microprice_snapshot_and_yfinance_adapter(tmp_path):
    assert microprice(99.0, 101.0, 30, 10) == pytest.approx(100.5)
    p = snapshot_path(tmp_path, "SPX", dt.date(2027, 3, 19), dt.datetime(2026, 12, 19, 21, 0))
    assert p.name == "SPX_20270319_2100.parquet" and p.parent.name == "20261219"

    class Frame:
        def __init__(self, recs):
            self.recs = recs

        def to_dict(self, orient):
            return self.recs

    class Chain:
        calls = Frame([{"contractSymbol": "X", "strike": 100.0, "bid": 1.0, "ask": 1.2, "lastPrice": 1.1, "lastTradeDate": "t", "volume": 3, "openInterest": 9}])
        puts = Frame([])
    r = chain_from_yfinance(Chain(), dt.date(2027, 3, 19))
    assert r[0]["kind"] == "C" and r[0]["strike"] == 100.0 and r[0]["expiry"] == "2027-03-19"


def test_parquet_round_trip(tmp_path):
    pytest.importorskip("pyarrow")
    from edlab.market.pipeline import read_parquet, to_parquet
    to_parquet(rows()[:2], tmp_path / "x.parquet", "2026-12-19T21:00:00Z")
    back = read_parquet(tmp_path / "x.parquet")
    assert back[0]["bid"] == 5.0 and back[1]["snapshot_utc"] == "2026-12-19T21:00:00Z"
