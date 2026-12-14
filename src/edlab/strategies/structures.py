from dataclasses import dataclass, field

import numpy as np

from edlab.formulas.black import bsm_greeks, bsm_price


@dataclass(frozen=True)
class Leg:
    kind: str
    strike: float
    expiry: float
    quantity: float


@dataclass
class Structure:
    name: str
    legs: list = field(default_factory=list)

    def payoff(self, S_T, at=None):
        S_T = np.asarray(S_T, dtype=float)
        out = np.zeros_like(S_T)
        for leg in self.legs:
            if at is not None and abs(leg.expiry - at) > 1e-12:
                continue
            intrinsic = np.maximum(S_T - leg.strike, 0.0) if leg.kind == "call" else np.maximum(leg.strike - S_T, 0.0)
            out += leg.quantity * intrinsic
        return out

    def value(self, S, r, q, vol_fn, t=0.0):
        total = 0.0
        for leg in self.legs:
            tau = max(leg.expiry - t, 1e-10)
            total += leg.quantity * float(bsm_price(S, leg.strike, tau, r, vol_fn(leg.strike, leg.expiry), q, leg.kind))
        return total

    def greeks(self, S, r, q, vol_fn, t=0.0):
        keys = ("delta", "gamma", "vega", "theta", "vanna", "volga")
        out = dict.fromkeys(keys, 0.0)
        for leg in self.legs:
            tau = max(leg.expiry - t, 1e-10)
            g = bsm_greeks(S, leg.strike, tau, r, vol_fn(leg.strike, leg.expiry), q, leg.kind)
            for k in keys:
                out[k] += leg.quantity * float(g[k])
        return out


def straddle(K, T, q=1.0):
    return Structure("straddle", [Leg("call", K, T, q), Leg("put", K, T, q)])


def strangle(Kp, Kc, T, q=1.0):
    return Structure("strangle", [Leg("put", Kp, T, q), Leg("call", Kc, T, q)])


def butterfly(K1, K2, K3, T, q=1.0):
    return Structure("butterfly", [Leg("call", K1, T, q), Leg("call", K2, T, -2 * q), Leg("call", K3, T, q)])


def iron_condor(Kp1, Kp2, Kc1, Kc2, T, q=1.0):
    return Structure("iron condor", [Leg("put", Kp1, T, q), Leg("put", Kp2, T, -q), Leg("call", Kc1, T, -q), Leg("call", Kc2, T, q)])


def risk_reversal(Kp, Kc, T, q=1.0):
    return Structure("risk reversal", [Leg("call", Kc, T, q), Leg("put", Kp, T, -q)])


def calendar(K, T1, T2, kind="call", q=1.0):
    return Structure("calendar", [Leg(kind, K, T1, -q), Leg(kind, K, T2, q)])


def diagonal(K1, T1, K2, T2, kind="call", q=1.0):
    return Structure("diagonal", [Leg(kind, K1, T1, -q), Leg(kind, K2, T2, q)])


def ratio_spread(K1, K2, T, ratio=2.0, kind="put", q=1.0):
    return Structure("ratio spread", [Leg(kind, K1, T, q), Leg(kind, K2, T, -ratio * q)])


def seagull(Kp_low, Kp_high, Kc, T, q=1.0):
    return Structure("seagull", [Leg("put", Kp_high, T, q), Leg("put", Kp_low, T, -q), Leg("call", Kc, T, -q)])
