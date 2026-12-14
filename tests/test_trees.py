import pytest

from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.methods.trees import binomial, binomial_richardson, trinomial

S, K, T, r, vol, q = 100.0, 105.0, 0.75, 0.05, 0.25, 0.02
REF_CALL = bsm_price(S, K, T, r, vol, q, "call")
REF_PUT = bsm_price(S, K, T, r, vol, q, "put")


@pytest.mark.parametrize("scheme,N,tol", [("crr", 2000, 3e-3), ("jr", 2000, 3e-3), ("tian", 2000, 3e-3), ("lr", 201, 2e-5)])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_converges_to_black_scholes(scheme, N, tol, kind):
    ref = REF_CALL if kind == "call" else REF_PUT
    assert binomial(S, K, T, r, vol, q, kind, N=N, scheme=scheme) == pytest.approx(ref, abs=tol)


def test_leisen_reimer_converges_at_second_order():
    e1 = abs(binomial(S, K, T, r, vol, q, N=51, scheme="lr") - REF_CALL)
    e2 = abs(binomial(S, K, T, r, vol, q, N=101, scheme="lr") - REF_CALL)
    assert 3.0 < e1 / e2 < 5.0


def test_crr_converges_at_first_order_on_average():
    errs = [abs(binomial(S, K, T, r, vol, q, N=n, scheme="crr") - REF_CALL) for n in (200, 201, 400, 401)]
    assert max(errs[2:]) < max(errs[:2])
    assert 0.5 * (errs[2] + errs[3]) < 0.75 * 0.5 * (errs[0] + errs[1])


def test_smoothing_and_richardson():
    bbs = binomial(S, K, T, r, vol, q, N=200, scheme="crr", smoothing=True)
    bbsr = binomial_richardson(S, K, T, r, vol, q, N=200, scheme="crr")
    assert abs(bbs - REF_CALL) < 5e-3
    assert abs(bbsr - REF_CALL) < 2e-4


def test_trinomial_converges():
    assert trinomial(S, K, T, r, vol, q, "put", N=1000) == pytest.approx(REF_PUT, abs=3e-3)


def test_european_put_call_parity_in_the_tree():
    c = binomial(S, K, T, r, vol, q, "call", N=301, scheme="lr")
    p = binomial(S, K, T, r, vol, q, "put", N=301, scheme="lr")
    import math
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-10)


def test_american_put_agrees_across_schemes():
    ref = binomial_richardson(S, K, T, r, vol, q, "put", american=True, N=1000, scheme="lr", smoothing=True)
    for value in (binomial(S, K, T, r, vol, q, "put", True, 4000, "crr"),
                  binomial(S, K, T, r, vol, q, "put", True, 2001, "lr"),
                  trinomial(S, K, T, r, vol, q, "put", True, 2000)):
        assert value == pytest.approx(ref, abs=2e-3)
    assert ref > REF_PUT + 0.05


def test_american_call_without_dividend_equals_european():
    am = binomial(S, K, T, r, vol, 0.0, "call", True, 501, "lr")
    eu = binomial(S, K, T, r, vol, 0.0, "call", False, 501, "lr")
    assert am == pytest.approx(eu, abs=1e-12)


def test_american_call_with_high_dividend_is_worth_more():
    am = binomial(S, 80.0, T, r, vol, 0.08, "call", True, 501, "lr")
    eu = binomial(S, 80.0, T, r, vol, 0.08, "call", False, 501, "lr")
    assert am > eu + 0.05


@pytest.mark.parametrize("scheme,N", [("crr", 2000), ("lr", 501)])
def test_tree_greeks_match_closed_form(scheme, N):
    g = binomial(S, K, T, r, vol, q, "call", N=N, scheme=scheme, greeks=True)
    ref = bsm_greeks(S, K, T, r, vol, q, "call")
    assert g["delta"] == pytest.approx(ref["delta"], abs=2e-3)
    assert g["gamma"] == pytest.approx(ref["gamma"], abs=5e-4)
    assert g["theta"] == pytest.approx(ref["theta"], abs=5e-2)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        binomial(S, K, T, r, vol, q, N=100, scheme="lr")
    with pytest.raises(ValueError):
        binomial(S, K, T, r, vol, q, N=100, scheme="unknown")
