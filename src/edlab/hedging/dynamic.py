import math
from dataclasses import dataclass

import numpy as np

from edlab.formulas.black import bsm_greeks, bsm_price


@dataclass
class HedgeResult:
    pnl: np.ndarray
    costs: np.ndarray
    trades: np.ndarray
    premium: float

    @property
    def mean(self):
        return float(self.pnl.mean())

    @property
    def std(self):
        return float(self.pnl.std(ddof=1))


def _delta(S, K, tau, r, vol, q, kind):
    return bsm_greeks(S, K, np.maximum(tau, 1e-12), r, vol, q, kind)["delta"]


def _payoff(S, K, kind):
    if kind == "call":
        return np.maximum(S - K, 0.0)
    if kind == "put":
        return np.maximum(K - S, 0.0)
    if kind == "straddle":
        return np.abs(S - K)
    raise ValueError(kind)


def _option_delta(S, K, tau, r, vol, q, kind):
    if kind == "straddle":
        return _delta(S, K, tau, r, vol, q, "call") + _delta(S, K, tau, r, vol, q, "put")
    return _delta(S, K, tau, r, vol, q, kind)


def _option_price(S, K, tau, r, vol, q, kind):
    if kind == "straddle":
        return bsm_price(S, K, tau, r, vol, q, "call") + bsm_price(S, K, tau, r, vol, q, "put")
    return bsm_price(S, K, tau, r, vol, q, kind)


def _option_gamma(S, K, tau, r, vol, q, kind):
    g = bsm_greeks(S, K, np.maximum(tau, 1e-12), r, vol, q, "call")["gamma"]
    return 2.0 * g if kind == "straddle" else g


def whalley_wilmott_halfwidth(S, K, tau, r, vol, q, kind, cost, risk_aversion):
    gamma = _option_gamma(S, K, tau, r, vol, q, kind)
    return (1.5 * math.exp(-r * tau) * cost * S * gamma ** 2 / risk_aversion) ** (1.0 / 3.0)


def hedge_paths(paths, K, T, r, price_vol, hedge_vol=None, q=0.0, kind="call", position=-1.0,
                cost=0.0, band=None, risk_aversion=1.0, rebalance_every=1):
    paths = np.atleast_2d(np.asarray(paths, dtype=float))
    n_paths, n_obs = paths.shape
    n = n_obs - 1
    dt = T / n
    hedge_vol = price_vol if hedge_vol is None else hedge_vol
    premium = float(_option_price(paths[0, 0], K, T, r, price_vol, q, kind))
    h = np.zeros(n_paths)
    cash = -position * premium * np.ones(n_paths)
    costs = np.zeros(n_paths)
    trades = np.zeros(n_paths)
    for i in range(n):
        S = paths[:, i]
        tau = T - i * dt
        if i % rebalance_every == 0:
            target = -position * _option_delta(S, K, tau, r, hedge_vol, q, kind)
            if band is None:
                new_h = target
            else:
                if band == "whalley-wilmott":
                    width = whalley_wilmott_halfwidth(S, K, tau, r, hedge_vol, q, kind, cost, risk_aversion)
                else:
                    width = float(band)
                new_h = np.clip(h, target - width, target + width)
                if i == 0:
                    new_h = target
            trade = new_h - h
            c = cost * np.abs(trade) * S
            cash -= trade * S + c
            costs += c
            trades += np.abs(trade)
            h = new_h
        cash = cash * math.exp(r * dt) + h * S * (math.exp(q * dt) - 1.0) * math.exp(r * dt)
    ST = paths[:, -1]
    c = cost * np.abs(h) * ST
    costs += c
    pnl = cash + h * ST - c + position * _payoff(ST, K, kind)
    return HedgeResult(pnl=pnl, costs=costs, trades=trades, premium=premium)


def derman_kamal_std(S, K, T, vol, n_rebalances, r=0.0, q=0.0):
    vega = bsm_greeks(S, K, T, r, vol, q, "call")["vega"]
    return math.sqrt(math.pi / 4.0) * vol * vega / math.sqrt(n_rebalances)


def leland_vol(vol, round_trip_cost, dt, position=-1.0):
    le = math.sqrt(2.0 / math.pi) * round_trip_cost / (vol * math.sqrt(dt))
    adj = 1.0 + le if position < 0 else 1.0 - le
    if adj <= 0:
        raise ValueError("Leland number too large for a long position")
    return vol * math.sqrt(adj)


def vol_mismatch_pnl_density(S, K, tau, r, implied_vol, realized_vol, q=0.0, kind="call", position=-1.0):
    gamma = _option_gamma(S, K, tau, r, implied_vol, q, kind)
    return -position * -0.5 * gamma * S ** 2 * (realized_vol ** 2 - implied_vol ** 2)


def smile_adjusted_delta(delta_bs, vega, spot, dvol_dlogspot):
    return delta_bs + vega * dvol_dlogspot / spot


def optimize_hedge(target, instruments, costs=None, weights=None, ridge=0.0):
    target = np.asarray(target, dtype=float)
    A = np.asarray(instruments, dtype=float)
    n_greeks, n_instr = A.shape
    W = np.diag(np.ones(n_greeks) if weights is None else np.asarray(weights, dtype=float))
    c = np.zeros(n_instr) if costs is None else np.asarray(costs, dtype=float)
    M = A.T @ W @ A + np.diag(c + ridge)
    return np.linalg.solve(M, -A.T @ W @ target)


def gamma_scalp(closes, K, T, implied_vol, r=0.0, q=0.0, kind="straddle", quantity=1.0, cost=0.0):
    closes = np.asarray(closes, dtype=float)
    res = hedge_paths(closes[None, :], K, T, r, implied_vol, q=q, kind=kind, position=quantity, cost=cost)
    n = len(closes) - 1
    dt = T / n
    rets = np.diff(np.log(closes))
    realized = float(np.sqrt(np.sum(rets ** 2) / T))
    gammas = np.array([_option_gamma(closes[i], K, T - i * dt, r, implied_vol, q, kind) for i in range(n)])
    simple = np.diff(closes) / closes[:-1]
    theory = float(np.sum(0.5 * quantity * gammas * closes[:-1] ** 2 * (simple ** 2 - implied_vol ** 2 * dt)))
    return {"pnl": float(res.pnl[0]), "premium": res.premium, "realized_vol": realized, "gamma_theory_pnl": theory}
