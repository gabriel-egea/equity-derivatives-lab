import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from edlab.formulas.black import black_price


@dataclass(frozen=True)
class Option:
    strike: float
    expiry: float
    kind: str
    quantity: float


@dataclass
class SurfaceBook:
    surface: object
    options: list = field(default_factory=list)
    stock: float = 0.0

    def add(self, strike, expiry, kind, quantity):
        self.options.append(Option(float(strike), float(expiry), kind, float(quantity)))
        return self

    def vols(self, spot_shift=0.0, R=1.0, vol_shift=None):
        s = self.surface
        out = []
        for o in self.options:
            F = float(s.forward(o.expiry))
            k = math.log(o.strike / F) - (1.0 - R) * spot_shift
            v = float(np.sqrt(s.total_variance(np.array([k]), o.expiry)[0] / o.expiry))
            if vol_shift is not None:
                v = v + float(vol_shift(o))
            out.append(max(v, 1e-6))
        return np.array(out)

    def value(self, spot_shift=0.0, R=1.0, vol_shift=None, time_shift=0.0):
        s = self.surface
        vols = self.vols(spot_shift, R, vol_shift)
        total = self.stock * s.S0 * math.exp(spot_shift)
        for o, v in zip(self.options, vols):
            T = max(o.expiry - time_shift, 1e-8)
            F = float(s.forward(o.expiry)) * math.exp(spot_shift)
            df = float(s.discount(o.expiry))
            total += o.quantity * float(black_price(F, o.strike, T, v, df, o.kind))
        return total

    def shadow_greeks(self, R=1.0, h=1e-3):
        S = self.surface.S0
        up, mid, dn = self.value(h, R), self.value(0.0, R), self.value(-h, R)
        delta = (up - dn) / (2 * h * S)
        gamma = (up - 2 * mid + dn) / (h * S) ** 2
        return {"delta": delta, "gamma": gamma, "dollar_delta": delta * S, "dollar_gamma_1pct": 0.5 * gamma * S * S * 1e-4}

    def vega_by_expiry(self, bump=0.01):
        base = self.value()
        out = {}
        for T in sorted({o.expiry for o in self.options}):
            out[T] = (self.value(vol_shift=lambda o, T=T: bump if o.expiry == T else 0.0) - base) / (bump * 100)
        return out

    def normalized_vega(self, ref_T=0.25, bump=0.01):
        buckets = self.vega_by_expiry(bump)
        return float(sum(v * math.sqrt(ref_T / T) for T, v in buckets.items())), buckets

    def call_delta(self, o):
        s = self.surface
        F = float(s.forward(o.expiry))
        v = float(np.sqrt(s.total_variance(np.array([math.log(o.strike / F)]), o.expiry)[0] / o.expiry))
        d1 = (math.log(F / o.strike) + 0.5 * v * v * o.expiry) / (v * math.sqrt(o.expiry))
        return float(norm.cdf(d1))

    def vega_by_delta(self, bump=0.01):
        nodes = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
        labels = ["10d call", "25d call", "ATM", "25d put", "10d put"]
        base = self.value()
        deltas = {o: self.call_delta(o) for o in self.options}
        out = {}
        for i, name in enumerate(labels):
            def shift(o, i=i):
                e = np.zeros(len(nodes))
                e[i] = 1.0
                return bump * float(np.interp(deltas[o], nodes, e))
            out[name] = (self.value(vol_shift=shift) - base) / (bump * 100)
        return out

    def scenario(self, spot_shift=0.0, vol_by_expiry=None, R=1.0, time_shift=0.0):
        shift = None if vol_by_expiry is None else (lambda o: float(vol_by_expiry(o.expiry)))
        return self.value(spot_shift, R, shift, time_shift) - self.value()


def pca_vol_scenarios(loadings, sd_scores, tenors, n_sd=2.0):
    L = np.asarray(loadings, float)
    out = {}
    for j, name in enumerate(["level", "slope", "curvature"][:L.shape[1]]):
        for sign in (1, -1):
            move = sign * n_sd * sd_scores[j] * L[:, j]
            out[f"{name}{'+' if sign > 0 else '-'}"] = (np.asarray(tenors, float), move)
    return out


def limit_utilization(exposures, limits):
    return {k: abs(exposures[k]) / limits[k] for k in limits if k in exposures}
