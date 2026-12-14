import math

import numpy as np
import pytest

from edlab.intuition.games import GridPosterior, expected_max_normal, market_making_game, winners_curse
from edlab.intuition.kelly import (growth_rate, kelly_binary, kelly_continuous, kelly_empirical, path_stats,
                                   simulate_wealth)


def test_kelly_binary_classic():
    assert kelly_binary(0.55, 1.0) == pytest.approx(0.10)
    assert kelly_binary(0.5, 2.0) == pytest.approx(0.25)
    assert kelly_binary(0.4, 1.0) < 0


def test_empirical_kelly_matches_binary_and_continuous():
    assert kelly_empirical([1.0, -1.0], [0.55, 0.45]) == pytest.approx(0.10, abs=1e-6)
    rng = np.random.default_rng(0)
    r = rng.normal(0.01, 0.05, 200000)
    assert kelly_empirical(r) == pytest.approx(kelly_continuous(0.01, 0.05), rel=0.1)


def test_growth_peaks_at_kelly_and_vanishes_near_twice_kelly():
    out, pr = [1.0, -1.0], [0.55, 0.45]
    g = [growth_rate(f, out, pr) for f in (0.05, 0.1, 0.15)]
    assert g[1] > g[0] and g[1] > g[2]
    assert growth_rate(0.2, out, pr) == pytest.approx(0.0, abs=1.5e-3)
    assert growth_rate(1.0, out, pr) == -np.inf


def test_overbetting_destroys_wealth_in_simulation():
    out, pr = np.array([1.0, -1.0]), np.array([0.55, 0.45])
    w1, dd1, m1 = simulate_wealth(0.10, out, pr, 3000, 4000, seed=1)
    w3, dd3, m3 = simulate_wealth(0.30, out, pr, 3000, 4000, seed=1)
    wh, ddh, mh = simulate_wealth(0.05, out, pr, 3000, 4000, seed=1)
    assert np.median(w1) > np.median(wh) > 1.0 > np.median(w3)
    assert np.mean(m1 < 0.5) == pytest.approx(0.5, abs=0.06)
    assert np.mean(mh < 0.5) == pytest.approx(0.125, abs=0.04)
    assert np.mean(m3 < 0.5) > 0.9
    assert np.median(ddh) < np.median(dd1) < np.median(dd3)


def test_path_stats():
    s = path_stats([0.1, -0.5, 0.2], 1.0)
    assert s["terminal_wealth"] == pytest.approx(1.1 * 0.5 * 1.2)
    assert s["max_drawdown"] == pytest.approx(0.5)
    assert path_stats([-1.5], 1.0)["ruined"]


def test_grid_posterior_conjugate_normal():
    grid = np.linspace(-10, 10, 4001)
    post = GridPosterior(grid, np.exp(-grid ** 2 / 2))
    post.update(np.exp(-(2.0 - grid) ** 2 / 2))
    assert post.mean == pytest.approx(1.0, abs=1e-4)
    assert post.std == pytest.approx(math.sqrt(0.5), abs=1e-4)


def test_market_making_game_learns_value():
    rows = market_making_game(true_value=130.0, prior_mean=100.0, prior_std=20.0, signal_noise=10.0, half_width=2.0, n_rounds=60, seed=4)
    assert abs(rows[-1, 1] - 130.0) < 4.0
    assert rows[-1, 3] < 0.25 * 20.0
    wide = market_making_game(130.0, 100.0, 20.0, 10.0, 15.0, 60, seed=4)
    assert abs(wide[10, 1] - 130.0) > abs(rows[10, 1] - 130.0)


def test_expected_max_normal_values():
    assert expected_max_normal(1) == 0.0
    assert expected_max_normal(2) == pytest.approx(1 / math.sqrt(math.pi), abs=1e-6)
    assert expected_max_normal(10) == pytest.approx(1.5388, abs=1e-3)


def test_winners_curse_and_shading():
    naive = winners_curse(10, 5.0, seed=2)
    assert naive["mean_winner_profit"] == pytest.approx(-naive["theory_overpayment"], abs=0.05)
    shaded = winners_curse(10, 5.0, shade=5.0 * expected_max_normal(10), seed=2)
    assert abs(shaded["mean_winner_profit"]) < 0.05
