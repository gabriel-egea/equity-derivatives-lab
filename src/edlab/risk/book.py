from dataclasses import dataclass, field

import numpy as np

from edlab.formulas.black import bsm_greeks, bsm_price


@dataclass(frozen=True)
class Position:
    strike: float
    expiry: float
    kind: str
    quantity: float
    vol: float


@dataclass
class Book:
    spot: float
    rate: float
    div: float = 0.0
    positions: list = field(default_factory=list)
    stock: float = 0.0

    def add(self, strike, expiry, kind, quantity, vol):
        self.positions.append(Position(strike, expiry, kind, quantity, vol))
        return self

    def value(self, spot=None, vol_shift=0.0, time_shift=0.0):
        S = self.spot if spot is None else spot
        total = self.stock * S
        for p in self.positions:
            tau = max(p.expiry - time_shift, 1e-10)
            total += p.quantity * bsm_price(S, p.strike, tau, self.rate, max(p.vol + vol_shift, 1e-6), self.div, p.kind)
        return total

    def greeks(self):
        keys = ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm")
        out = {k: 0.0 for k in keys}
        out["delta"] += self.stock
        for p in self.positions:
            g = bsm_greeks(self.spot, p.strike, p.expiry, self.rate, p.vol, self.div, p.kind)
            for k in keys:
                out[k] += p.quantity * g[k]
        return out

    def cash_greeks(self):
        g = self.greeks()
        S = self.spot
        return {"dollar_delta": g["delta"] * S, "dollar_gamma_1pct": 0.5 * g["gamma"] * S * S * 1e-4,
                "vega_per_vol_pt": g["vega"] / 100.0, "theta_per_day": g["theta"] / 365.0}

    def delta_hedge(self):
        self.stock -= self.greeks()["delta"]
        return self

    def vega_by_expiry(self):
        buckets = {}
        for p in self.positions:
            v = p.quantity * bsm_greeks(self.spot, p.strike, p.expiry, self.rate, p.vol, self.div, p.kind)["vega"] / 100.0
            buckets[p.expiry] = buckets.get(p.expiry, 0.0) + v
        return dict(sorted(buckets.items()))

    def scenario_grid(self, spot_moves, vol_moves, time_shift=0.0):
        base = self.value()
        return np.array([[self.value(self.spot * (1 + ds), dv, time_shift) - base for dv in vol_moves] for ds in spot_moves])

    def pnl_explain(self, new_spot, vol_shift, dt):
        g = self.greeks()
        dS = new_spot - self.spot
        dv = vol_shift
        terms = {"delta": g["delta"] * dS, "gamma": 0.5 * g["gamma"] * dS * dS, "vega": g["vega"] * dv,
                 "theta": g["theta"] * dt, "vanna": g["vanna"] * dS * dv, "volga": 0.5 * g["volga"] * dv * dv}
        actual = self.value(new_spot, vol_shift, dt) - self.value()
        terms["unexplained"] = actual - sum(terms.values())
        terms["actual"] = actual
        return terms

    def historical_pnl(self, returns, vol_shifts, dt=1.0 / 252, method="full"):
        returns, vol_shifts = np.asarray(returns, float), np.asarray(vol_shifts, float)
        if method == "full":
            base = self.value()
            return np.array([self.value(self.spot * (1 + r), dv, dt) - base for r, dv in zip(returns, vol_shifts)])
        g = self.greeks()
        dS = self.spot * returns
        pnl = g["delta"] * dS + 0.5 * g["gamma"] * dS * dS + g["theta"] * dt
        if method == "delta_gamma_vega":
            pnl = pnl + g["vega"] * vol_shifts
        return pnl


def var_es(pnl, alpha=0.99):
    losses = np.sort(-np.asarray(pnl, float))
    var = float(np.quantile(losses, alpha))
    es = float(losses[losses >= var].mean())
    return var, es
