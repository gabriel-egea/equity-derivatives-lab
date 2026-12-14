import math

import numpy as np
import pytest
from scipy.stats import norm

from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.risk.book import Book, var_es


def test_single_option_book_matches_formulas():
    b = Book(100.0, 0.05, 0.01).add(105.0, 0.5, "call", 3.0, 0.25)
    assert b.value() == pytest.approx(3 * bsm_price(100, 105, 0.5, 0.05, 0.25, 0.01))
    assert b.greeks()["vega"] == pytest.approx(3 * bsm_greeks(100, 105, 0.5, 0.05, 0.25, 0.01)["vega"])


def test_synthetic_forward_has_no_gamma_or_vega():
    b = Book(100.0, 0.05, 0.02).add(100.0, 1.0, "call", 1, 0.2).add(100.0, 1.0, "put", -1, 0.2)
    g = b.greeks()
    assert g["gamma"] == pytest.approx(0.0, abs=1e-12)
    assert g["vega"] == pytest.approx(0.0, abs=1e-10)
    assert g["delta"] == pytest.approx(math.exp(-0.02), abs=1e-12)


def test_delta_hedge_and_grid_origin():
    b = Book(100.0, 0.03).add(100.0, 0.25, "call", -10, 0.2).add(90.0, 0.25, "put", 5, 0.3).delta_hedge()
    assert b.greeks()["delta"] == pytest.approx(0.0, abs=1e-10)
    grid = b.scenario_grid([-0.1, 0.0, 0.1], [-0.05, 0.0, 0.05])
    assert grid[1, 1] == pytest.approx(0.0, abs=1e-10)


def test_short_gamma_book_loses_on_both_sides():
    b = Book(100.0, 0.03).add(100.0, 0.25, "call", -10, 0.2).add(100.0, 0.25, "put", -10, 0.2).delta_hedge()
    grid = b.scenario_grid([-0.05, 0.0, 0.05], [0.0])
    assert grid[0, 0] < 0 and grid[2, 0] < 0


def test_pnl_explain_residual_is_small_for_small_moves_and_grows_for_large():
    b = Book(100.0, 0.03).add(100.0, 0.25, "call", 1, 0.2)
    small = b.pnl_explain(100.5, 0.002, 1 / 252)
    large = b.pnl_explain(110.0, 0.05, 1 / 252)
    assert abs(small["unexplained"]) < 1e-2 * abs(small["actual"])
    assert abs(large["unexplained"]) > 10 * abs(small["unexplained"])


def test_delta_gamma_matches_full_revaluation_for_small_moves():
    b = Book(100.0, 0.03).add(100.0, 0.5, "call", 1, 0.2)
    r = np.array([-0.002, 0.001, 0.003])
    full = b.historical_pnl(r, np.zeros(3), method="full")
    dg = b.historical_pnl(r, np.zeros(3), method="delta_gamma")
    assert np.allclose(full, dg, atol=2e-4)


def test_var_es_of_normal_pnl():
    pnl = np.random.default_rng(0).standard_normal(1_000_000)
    var, es = var_es(pnl, 0.99)
    assert var == pytest.approx(norm.ppf(0.99), abs=0.01)
    assert es == pytest.approx(norm.pdf(norm.ppf(0.99)) / 0.01, abs=0.02)
    assert es > var


def test_vega_buckets_sum_to_total_vega():
    b = Book(100.0, 0.03).add(100, 0.25, "call", -5, 0.2).add(100, 1.0, "call", 3, 0.2)
    assert sum(b.vega_by_expiry().values()) == pytest.approx(b.greeks()["vega"] / 100.0)
    assert list(b.vega_by_expiry()) == [0.25, 1.0]
