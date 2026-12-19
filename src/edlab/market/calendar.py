import datetime as dt
from dataclasses import dataclass

import numpy as np

SPECIAL_CLOSURES = {dt.date(2004, 6, 11), dt.date(2007, 1, 2), dt.date(2012, 10, 29), dt.date(2012, 10, 30),
                    dt.date(2018, 12, 5), dt.date(2025, 1, 9)}


def easter(year):
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def nth_weekday(year, month, weekday, n):
    d = dt.date(year, month, 1)
    first = d + dt.timedelta(days=(weekday - d.weekday()) % 7)
    return first + dt.timedelta(weeks=n - 1)


def last_weekday(year, month, weekday):
    d = dt.date(year, month + 1, 1) - dt.timedelta(days=1) if month < 12 else dt.date(year, 12, 31)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def observed(d):
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def nyse_holidays(year):
    h = set()
    ny = dt.date(year, 1, 1)
    if ny.weekday() != 5:
        h.add(observed(ny))
    h.add(nth_weekday(year, 1, 0, 3))
    h.add(nth_weekday(year, 2, 0, 3))
    h.add(easter(year) - dt.timedelta(days=2))
    h.add(last_weekday(year, 5, 0))
    if year >= 2022:
        h.add(observed(dt.date(year, 6, 19)))
    h.add(observed(dt.date(year, 7, 4)))
    h.add(nth_weekday(year, 9, 0, 1))
    h.add(nth_weekday(year, 11, 3, 4))
    h.add(observed(dt.date(year, 12, 25)))
    h.update(d for d in SPECIAL_CLOSURES if d.year == year)
    return h


def is_business_day(d):
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def business_days(start, end):
    out, d = [], start
    while d <= end:
        if is_business_day(d):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def count_business_days(start, end):
    return len(business_days(start + dt.timedelta(days=1), end))


def monthly_expiry(year, month):
    d = nth_weekday(year, month, 4, 3)
    while not is_business_day(d):
        d -= dt.timedelta(days=1)
    return d


def year_fraction(start, end, convention="ACT/365F"):
    if convention == "ACT/365F":
        return (end - start).days / 365.0
    if convention == "ACT/360":
        return (end - start).days / 360.0
    if convention == "30/360":
        d1, d2 = min(start.day, 30), end.day
        if d1 == 30 and d2 == 31:
            d2 = 30
        return (360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1) / 360.0
    if convention == "BUS/252":
        return count_business_days(start, end) / 252.0
    raise ValueError(convention)


@dataclass(frozen=True)
class VarianceClock:
    non_trading_day_weight: float = 0.0
    event_weights: tuple = ()

    def weight(self, d):
        if is_business_day(d):
            extra = sum(w for day, w in self.event_weights if day == d)
            return 1.0 + extra
        return self.non_trading_day_weight

    def variance_time(self, start, end, days_per_year=252.0):
        total, d = 0.0, start + dt.timedelta(days=1)
        while d <= end:
            total += self.weight(d)
            d += dt.timedelta(days=1)
        return total / days_per_year

    def vol_conversion(self, calendar_vol, start, end):
        return calendar_vol * np.sqrt(year_fraction(start, end) / self.variance_time(start, end))


@dataclass(frozen=True)
class ContractSpec:
    root: str
    multiplier: float
    exercise: str
    settlement: str
    settlement_time: str
    expiries: str


CONTRACTS = {
    "SPX": ContractSpec("SPX", 100.0, "european", "cash", "AM (special opening quotation)", "third Friday, monthly"),
    "SPXW": ContractSpec("SPXW", 100.0, "european", "cash", "PM (closing)", "every trading day (0DTE) plus end of month"),
    "SPY": ContractSpec("SPY", 100.0, "american", "physical (100 shares)", "PM", "daily, weekly, monthly, quarterly"),
    "ES": ContractSpec("ES", 50.0, "american (quarterly), european (some weeklies)", "into futures", "AM for quarterlies", "quarterly, monthly, weekly"),
    "SX5E": ContractSpec("OESX", 10.0, "european", "cash", "noon CET (average of 12:00 to 12:05)", "third Friday, monthly"),
}
