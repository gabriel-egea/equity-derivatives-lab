import numpy as np
import pytest

from edlab.formulas.black import bsm_forward, bsm_price
from edlab.market.parity import forward_from_pair, implied_forward

S, T, r, q, vol = 7000.0, 0.26, 0.04, 0.012, 0.2
K = np.arange(6000.0, 8001.0, 50.0)
CALLS = bsm_price(S, K, T, r, vol, q, "call")
PUTS = bsm_price(S, K, T, r, vol, q, "put")


def test_exact_prices_recover_forward_rate_and_dividend_yield():
    fit = implied_forward(K, CALLS, PUTS, T)
    assert fit.forward == pytest.approx(bsm_forward(S, T, r, q), rel=1e-12)
    assert fit.rate == pytest.approx(r, abs=1e-12)
    assert fit.dividend_yield(S) == pytest.approx(q, abs=1e-12)
    assert fit.used.all()


def test_single_pair_forward():
    df = np.exp(-r * T)
    assert forward_from_pair(K[10], CALLS[10], PUTS[10], df) == pytest.approx(bsm_forward(S, T, r, q), rel=1e-12)


def test_bid_ask_noise_pins_the_forward_but_only_roughly_the_rate():
    fwd_err, rate_err = [], []
    for seed in range(200):
        noise = np.random.default_rng(seed).uniform(-0.5, 0.5, size=(2, K.size))
        fit = implied_forward(K, CALLS + noise[0], PUTS + noise[1], T)
        fwd_err.append(fit.forward - bsm_forward(S, T, r, q))
        rate_err.append(fit.rate - r)
    fwd_err, rate_err = np.array(fwd_err), np.array(rate_err)
    assert abs(fwd_err.mean()) < 0.05 and fwd_err.std() < 0.2
    assert abs(rate_err.mean()) < 1e-4 and 2e-4 < rate_err.std() < 6e-4


def test_stale_quotes_are_rejected():
    bad = CALLS.copy()
    bad[[5, 20, 33]] += np.array([180.0, -95.0, 60.0])
    fit = implied_forward(K, bad, PUTS, T)
    assert not fit.used[[5, 20, 33]].any()
    assert fit.used.sum() == K.size - 3
    assert fit.forward == pytest.approx(bsm_forward(S, T, r, q), rel=1e-10)


def test_known_rate_gives_dividend_yield_net_of_that_rate():
    fit = implied_forward(K, CALLS, PUTS, T)
    assert fit.dividend_yield(S, rate=0.05) == pytest.approx(0.05 - (r - q), abs=1e-12)
