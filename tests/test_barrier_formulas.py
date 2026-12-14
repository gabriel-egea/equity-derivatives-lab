import itertools

import numpy as np
import pytest

from edlab.formulas.barrier import barrier_price
from edlab.formulas.black import bsm_price

CASES = list(itertools.product(("call", "put"), ("down", "up"), (90.0, 100.0, 110.0), (0.0, 0.03)))


@pytest.mark.parametrize("kind,direction,K,q", CASES)
def test_in_plus_out_equals_vanilla(kind, direction, K, q):
    S, T, r, vol = 100.0, 1.0, 0.05, 0.25
    H = 80.0 if direction == "down" else 125.0
    i = barrier_price(S, K, H, T, r, vol, q, kind, f"{direction}-and-in")
    o = barrier_price(S, K, H, T, r, vol, q, kind, f"{direction}-and-out")
    assert i + o == pytest.approx(bsm_price(S, K, T, r, vol, q, kind), abs=1e-10)
    assert i >= -1e-12 and o >= -1e-12


def test_barrier_far_away_is_vanilla():
    v = bsm_price(100, 100, 1, 0.05, 0.2)
    assert barrier_price(100, 100, 1.0, 1, 0.05, 0.2, 0.0, "call", "down-and-out") == pytest.approx(v, abs=1e-8)
    assert barrier_price(100, 100, 1.0, 1, 0.05, 0.2, 0.0, "call", "down-and-in") == pytest.approx(0.0, abs=1e-8)


def test_spot_beyond_barrier_raises():
    with pytest.raises(ValueError):
        barrier_price(100, 100, 105, 1, 0.05, 0.2, 0.0, "call", "down-and-out")
