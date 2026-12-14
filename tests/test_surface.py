import csv
import math

import numpy as np
import pytest

from edlab.formulas.black import black_price
from edlab.market.chain import build_slice, forward_carry_between
from edlab.vol.ssvi import SSVI, fit_ssvi


def write_chain(path, F, DF, T, vol_fn, strikes, half_spread=0.05):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["contract", "kind", "last_trade", "strike", "last", "bid", "ask", "volume", "oi", "iv"])
        w.writeheader()
        for K in strikes:
            v = vol_fn(math.log(K / F))
            for kind, name in (("C", "call"), ("P", "put")):
                p = float(black_price(F, K, T, v, DF, name))
                w.writerow({"contract": f"SPX2X{kind}{int(K)}", "kind": kind, "last_trade": "", "strike": K, "last": p,
                            "bid": max(p - half_spread, 0.0), "ask": p + half_spread, "volume": 1, "oi": 1, "iv": ""})


def test_build_slice_recovers_forward_discount_and_smile(tmp_path):
    F, DF, T = 7000.0, math.exp(-0.045 * 0.5), 0.5
    smile = lambda k: 0.2 - 0.3 * k + 0.2 * k * k
    path = tmp_path / "chain.csv"
    write_chain(path, F, DF, T, smile, np.arange(4500.0, 9000.0, 50.0))
    s = build_slice(path, T, "SPX2")
    assert s.forward == pytest.approx(F, abs=0.05)
    assert s.discount == pytest.approx(DF, abs=1e-6)
    assert s.rate == pytest.approx(0.045, abs=2e-5)
    assert np.max(np.abs(s.mid_vol - np.array([smile(x) for x in s.k]))) < 1e-4
    assert np.all(s.bid_vol <= s.mid_vol) and np.all(s.mid_vol <= s.ask_vol)
    assert set(s.kinds[s.strikes < F]) == {"P"} and set(s.kinds[s.strikes > F]) == {"C"}
    assert s.atm_vol() == pytest.approx(0.2, abs=1e-3)


def test_forward_carry_between_two_slices(tmp_path):
    S, r, q = 7000.0, 0.05, 0.012
    out = []
    for T in (0.25, 0.75):
        F, DF = S * math.exp((r - q) * T), math.exp(-r * T)
        path = tmp_path / f"c{T}.csv"
        write_chain(path, F, DF, T, lambda k: 0.2, np.arange(5000.0, 9000.0, 50.0))
        out.append(build_slice(path, T, "SPX2"))
    c = forward_carry_between(*out)
    assert c["forward_rate"] == pytest.approx(r, abs=1e-4)
    assert c["dividend_yield"] == pytest.approx(q, abs=1e-4)


def test_ssvi_shape_and_arbitrage_conditions():
    s = SSVI(-0.7, 1.2, 0.45)
    th = np.array([0.004, 0.01, 0.02, 0.04])
    for t in th:
        assert float(s.total_variance(0.0, t)) == pytest.approx(t)
    assert float(s.total_variance(-0.2, 0.02)) > float(s.total_variance(0.2, 0.02))
    assert s.is_butterfly_free(th) and s.is_calendar_free(th)
    assert not s.is_calendar_free(th[::-1])
    assert not SSVI(-0.7, 30.0, 0.0).is_butterfly_free(np.array([0.5]))
    k = np.linspace(-1.5, 1.5, 3001)
    for t in th:
        assert np.all(np.diff(s.total_variance(k, t)) != 0)
    for t1, t2 in zip(th[:-1], th[1:]):
        assert np.all(s.total_variance(k, t2) >= s.total_variance(k, t1))


def test_ssvi_durrleman_positive_on_wide_axis():
    s = SSVI(-0.7, 1.2, 0.45)
    k = np.linspace(-2.0, 2.0, 4001)
    for t in (0.004, 0.04):
        w = s.total_variance(k, t)
        w1 = np.gradient(w, k)
        w2 = np.gradient(w1, k)
        g = (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2
        assert g[5:-5].min() > 0


def test_fit_ssvi_recovers_parameters():
    true = SSVI(-0.65, 1.4, 0.4)
    th = np.array([0.004, 0.01, 0.02, 0.04])
    ks = [np.linspace(-0.4, 0.2, 40) * math.sqrt(t / 0.01) for t in th]
    ws = [true.total_variance(k, t) for k, t in zip(ks, th)]
    fit = fit_ssvi(ks, ws, [np.ones_like(k) for k in ks], th)
    assert fit.rho == pytest.approx(-0.65, abs=1e-4)
    assert fit.eta == pytest.approx(1.4, abs=1e-3)
    assert fit.gamma == pytest.approx(0.4, abs=1e-3)
