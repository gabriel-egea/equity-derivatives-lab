import math

import numpy as np
import pytest

from edlab.formulas.black import bsm_price
from edlab.formulas.dividends_bs import bos_vandermark, escrowed, haug_haug_lewis, strike_adjusted
from edlab.methods.american import ALOBoundary, alo_call, alo_put
from edlab.methods.pde import black_scholes_pde
from edlab.methods.trees_adv import (dividend_tree_interpolated, dividend_tree_nonrecombining, implied_tree_local_vol,
                                     implied_trinomial, tree_price, trinomial_amm, trinomial_plain)

REF_PUT = 6.090357
ARGS = (100.0, 100.0, 1.0, 0.05, 0.25, 0.5, 4.0)


def mc_dividend_call(S, K, T, r, vol, td, D, n=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    s = S * np.exp((r - 0.5 * vol ** 2) * td + vol * math.sqrt(td) * z1) - D
    sT = np.maximum(s, 0) * np.exp((r - 0.5 * vol ** 2) * (T - td) + vol * math.sqrt(T - td) * z2)
    pay = math.exp(-r * T) * np.maximum(sT - K, 0)
    return pay.mean(), pay.std() / math.sqrt(n)


def test_haug_haug_lewis_matches_monte_carlo_and_pde():
    mc, se = mc_dividend_call(*ARGS)
    hhl = haug_haug_lewis(*ARGS)
    assert hhl == pytest.approx(mc, abs=4 * se)
    assert black_scholes_pde(*ARGS[:5], 0.0, "call", dividends=[ARGS[5:]], n_space=800, n_time=800).price == pytest.approx(hhl, abs=2e-3)
    assert haug_haug_lewis(100.0, 100.0, 1.0, 0.05, 0.25, 2.0, 4.0) == pytest.approx(float(bsm_price(100.0, 100.0, 1.0, 0.05, 0.25)))


def test_dividend_approximations_bias_ordering():
    hhl = haug_haug_lewis(*ARGS)
    S, K, T, r, v, td, D = ARGS
    esc = escrowed(S, K, T, r, v, [td], [D])
    adj = strike_adjusted(S, K, T, r, v, [td], [D])
    bv = bos_vandermark(S, K, T, r, v, [td], [D])
    assert esc < hhl < adj
    assert abs(bv - hhl) < 0.1 * abs(esc - hhl)


def test_pde_applies_each_dividend_once_at_any_grid():
    p = [black_scholes_pde(*ARGS[:5], 0.0, "call", dividends=[ARGS[5:]], n_space=n, n_time=n).price for n in (200, 400, 800, 1600)]
    assert max(p) - min(p) < 2e-3


def test_dividend_trees_agree_with_hhl_and_pde():
    hhl = haug_haug_lewis(*ARGS)
    assert dividend_tree_nonrecombining(*ARGS, N=200) == pytest.approx(hhl, abs=0.01)
    assert dividend_tree_interpolated(*ARGS, N=800) == pytest.approx(hhl, abs=0.01)
    am = black_scholes_pde(*ARGS[:5], 0.0, "call", american=True, dividends=[ARGS[5:]], n_space=800, n_time=800).price
    assert dividend_tree_nonrecombining(*ARGS, american=True, N=200) == pytest.approx(am, abs=0.01)
    assert dividend_tree_interpolated(*ARGS, american=True, N=800) == pytest.approx(am, abs=0.01)
    assert am > hhl + 0.05


def test_alo_american_put_and_call():
    p, b = alo_put(100.0, 100.0, 1.0, 0.05, 0.2)
    assert p == pytest.approx(REF_PUT, abs=3e-5)
    assert b.iterations_used < 25
    assert float(b(0.0)) == pytest.approx(100.0)
    tau = np.linspace(0.01, 1.0, 20)
    assert np.all(np.diff(b(tau)) < 0)
    pa, _ = alo_put(100.0, 100.0, 1.0, 0.05, 0.2, scheme="A")
    assert pa == pytest.approx(REF_PUT, abs=3e-5)
    for args in ((100.0, 100.0, 0.25, 0.08, 0.3, 0.04), (110.0, 100.0, 3.0, 0.06, 0.35, 0.02)):
        pde = black_scholes_pde(*args[:5], args[5], "put", american=True, n_space=1200, n_time=1200).price
        assert alo_put(*args)[0] == pytest.approx(pde, abs=2e-4)
        assert alo_put(*args, scheme="A")[0] == pytest.approx(pde, abs=2e-4)
    c, _ = alo_call(100.0, 100.0, 1.0, 0.03, 0.25, 0.06)
    pde = black_scholes_pde(100.0, 100.0, 1.0, 0.03, 0.25, 0.06, "call", american=True, n_space=1200, n_time=1200).price
    assert c == pytest.approx(pde, abs=2e-4)
    assert alo_put(60.0, 100.0, 1.0, 0.05, 0.2)[0] == pytest.approx(40.0)


def test_amm_halves_error_of_plain_trinomial():
    for N in (25, 50, 100):
        e_plain = abs(trinomial_plain(100.0, 100.0, 1.0, 0.05, 0.2, N=N) - REF_PUT)
        e_amm = abs(trinomial_amm(100.0, 100.0, 1.0, 0.05, 0.2, N=N) - REF_PUT)
        assert e_amm < 0.65 * e_plain


def test_implied_trinomial_reprices_the_smile():
    smile = lambda K, t: 0.2 - 0.15 * math.log(K / 100.0)
    call = lambda K, t: float(bsm_price(100.0, K, t, 0.03, smile(K, t)))
    put = lambda K, t: float(bsm_price(100.0, K, t, 0.03, smile(K, t), 0.0, "put"))
    tr = implied_trinomial(100.0, 0.03, 0.0, 1.0, 30, call, put, vol_guess=0.25)
    for n, p in enumerate(tr["probs"]):
        s_now = tr["levels"][n]
        assert not np.any(p[3] & (np.abs(np.log(s_now / 100.0)) < 0.3))
    last = tr["levels"][-1]
    for K in last[(last > 75) & (last < 130)]:
        assert tree_price(tr, lambda s, K=K: np.maximum(s - K, 0), 0.03) == pytest.approx(call(K, 1.0), abs=1e-8)
    s, lv = implied_tree_local_vol(tr)[15]
    i = int(np.argmin(np.abs(s - 100.0)))
    assert lv[i - 2] > lv[i] > lv[i + 2]
    flat = implied_trinomial(100.0, 0.03, 0.0, 1.0, 20, lambda K, t: float(bsm_price(100.0, K, t, 0.03, 0.2)),
                             lambda K, t: float(bsm_price(100.0, K, t, 0.03, 0.2, 0.0, "put")))
    s, lv = implied_tree_local_vol(flat)[10]
    assert np.allclose(lv[8:-8], 0.2, atol=0.01)
