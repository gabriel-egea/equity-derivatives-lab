import csv
from dataclasses import dataclass

import numpy as np

from edlab.market.parity import implied_forward
from edlab.vol.implied import implied_vol_black


@dataclass
class Slice:
    expiry: float
    forward: float
    discount: float
    strikes: np.ndarray
    kinds: np.ndarray
    bid_vol: np.ndarray
    ask_vol: np.ndarray
    mid_vol: np.ndarray
    pairs_used: int

    @property
    def rate(self):
        return -np.log(self.discount) / self.expiry

    @property
    def k(self):
        return np.log(self.strikes / self.forward)

    @property
    def total_variance(self):
        return self.mid_vol ** 2 * self.expiry

    def atm_vol(self):
        return float(np.interp(0.0, self.k, self.mid_vol))


def read_quotes(path, root=None):
    rows = []
    for row in csv.DictReader(open(path)):
        if root is not None and not row["contract"].startswith(root):
            continue
        bid, ask = float(row["bid"] or 0), float(row["ask"] or 0)
        rows.append((float(row["strike"]), row["kind"], bid, ask))
    return rows


def build_slice(path, expiry, root=None, min_moneyness=0.5, max_moneyness=1.5, max_rel_spread=0.5):
    quotes = {}
    for K, kind, bid, ask in read_quotes(path, root):
        if bid > 0 and ask > bid:
            quotes.setdefault(K, {})[kind] = (bid, ask)
    pairs = [(K, q["C"], q["P"]) for K, q in sorted(quotes.items()) if "C" in q and "P" in q]
    K = np.array([p[0] for p in pairs])
    C = np.array([0.5 * sum(p[1]) for p in pairs])
    P = np.array([0.5 * sum(p[2]) for p in pairs])
    spread = np.array([np.hypot(p[1][1] - p[1][0], p[2][1] - p[2][0]) for p in pairs])
    fit = implied_forward(K, C, P, expiry, weights=1.0 / spread ** 2)
    F, DF = fit.forward, fit.discount
    strikes, kinds, bv, av, mv = [], [], [], [], []
    for strike, q in sorted(quotes.items()):
        kind = "P" if strike < F else "C"
        if kind not in q or not (min_moneyness * F < strike < max_moneyness * F):
            continue
        bid, ask = q[kind]
        if (ask - bid) / (0.5 * (ask + bid)) > max_rel_spread:
            continue
        name = "put" if kind == "P" else "call"
        b = implied_vol_black(bid, F, strike, expiry, DF, name)
        a = implied_vol_black(ask, F, strike, expiry, DF, name)
        m = implied_vol_black(0.5 * (bid + ask), F, strike, expiry, DF, name)
        if np.isfinite(b) and np.isfinite(a) and np.isfinite(m):
            strikes.append(strike)
            kinds.append(kind)
            bv.append(b)
            av.append(a)
            mv.append(m)
    return Slice(expiry, F, DF, np.array(strikes), np.array(kinds), np.array(bv), np.array(av), np.array(mv), int(fit.used.sum()))


def forward_carry_between(s1, s2):
    dt = s2.expiry - s1.expiry
    rate = np.log(s1.discount / s2.discount) / dt
    carry = np.log(s2.forward / s1.forward) / dt
    return {"forward_rate": float(rate), "carry": float(carry), "dividend_yield": float(rate - carry)}
