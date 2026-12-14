import math
from dataclasses import dataclass

import numpy as np

from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.marketmaking.quoting import avellaneda_stoikov


@dataclass
class MMResult:
    pnl: np.ndarray
    inventory: np.ndarray
    trades: np.ndarray

    def stats(self):
        return {"mean_pnl": float(self.pnl.mean()), "std_pnl": float(self.pnl.std(ddof=1)),
                "mean_trades": float(self.trades.mean()), "std_final_inventory": float(self.inventory.std(ddof=1))}


def simulate_avellaneda_stoikov(strategy="inventory", n_paths=1000, s0=100.0, T=1.0, dt=0.005, sigma=2.0,
                                gamma=0.1, kappa=1.5, A=140.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(round(T / dt))
    s = np.full(n_paths, s0)
    q = np.zeros(n_paths)
    cash = np.zeros(n_paths)
    trades = np.zeros(n_paths)
    for i in range(n):
        tau = T - i * dt
        if strategy == "inventory":
            bid, ask, _ = avellaneda_stoikov(s, q, gamma, sigma, tau, kappa)
        elif strategy == "symmetric":
            bid, ask, _ = avellaneda_stoikov(s, 0.0, gamma, sigma, tau, kappa)
        else:
            raise ValueError(strategy)
        lam_b = A * np.exp(-kappa * (s - bid)) * dt
        lam_a = A * np.exp(-kappa * (ask - s)) * dt
        hit_b = rng.random(n_paths) < lam_b
        hit_a = rng.random(n_paths) < lam_a
        q += hit_b.astype(float) - hit_a
        cash += np.where(hit_a, ask, 0.0) - np.where(hit_b, bid, 0.0)
        trades += hit_b + hit_a
        s = s + sigma * math.sqrt(dt) * np.where(rng.random(n_paths) < 0.5, 1.0, -1.0)
    return MMResult(cash + q * s, q, trades)


def informed_flow_expected_pnl(half_spread, jump, informed_share, noise_scale):
    noise_fill = math.exp(-half_spread / noise_scale)
    informed = informed_share * max(jump - half_spread, 0.0) if half_spread < jump else 0.0
    return (1.0 - informed_share) * noise_fill * half_spread - informed


def simulate_informed_flow(half_spread, jump=1.0, informed_share=0.2, noise_scale=0.5, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    move = np.where(rng.random(n) < 0.5, jump, -jump)
    informed = rng.random(n) < informed_share
    noise_side = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    noise_accept = rng.exponential(noise_scale, n) > half_spread
    inf_trade = informed & (jump > half_spread)
    side = np.where(informed, np.sign(move), noise_side)
    traded = np.where(informed, inf_trade, noise_accept)
    edge = half_spread
    markout = -side * move
    pnl = np.where(traded, edge + markout, 0.0)
    return {"pnl_per_arrival": float(pnl.mean()), "fill_rate": float(traded.mean()),
            "edge_per_trade": float(edge), "markout_per_trade": float(markout[traded].mean()) if traded.any() else 0.0,
            "informed_share_of_fills": float((informed & traded).sum() / max(traded.sum(), 1))}


def glosten_milgrom_path(v_low, v_high, true_high, informed_share, n_trades, prior=0.5, seed=0):
    from edlab.marketmaking.quoting import glosten_milgrom
    rng = np.random.default_rng(seed)
    p = prior
    rows = []
    for _ in range(n_trades):
        bid, ask, post_buy, post_sell = glosten_milgrom(v_low, v_high, p, informed_share)
        if rng.random() < informed_share:
            buy = true_high
        else:
            buy = rng.random() < 0.5
        rows.append((bid, ask, p))
        p = post_buy if buy else post_sell
    return np.array(rows)


def pin_risk(strike, close, after_hours_vol, weekend_vol, contracts=100, n=100000, exercise_noise=0.25, seed=0):
    rng = np.random.default_rng(seed)
    s_ah = close * np.exp(after_hours_vol * rng.standard_normal(n))
    p_ex = 1.0 / (1.0 + np.exp(-(s_ah - strike) / (exercise_noise * close * after_hours_vol + 1e-12)))
    assigned = rng.binomial(contracts, p_ex)
    hedge = contracts if close > strike else 0
    s_mon = s_ah * np.exp(weekend_vol * rng.standard_normal(n))
    pnl = hedge * (s_mon - close) - assigned * (s_mon - strike) + contracts * max(close - strike, 0.0)
    return pnl, assigned


def simulate_option_market_maker(spot, vix, skew, flow_put_share=0.6, trades_per_day=20, size=10,
                                 half_width_vol=0.005, skew_per_vega=0.0, kappa_vol=200.0, tenor_days=21, seed=0):
    rng = np.random.default_rng(seed)
    n_days = len(spot)
    K = np.empty(0)
    exp_day = np.empty(0, dtype=int)
    is_call = np.empty(0, dtype=bool)
    qty = np.empty(0)
    hedge = 0.0
    daily = []

    def vols(S, v, strikes):
        return np.maximum(v + skew * np.log(strikes / S), 0.03)

    def book_value(S, v, day):
        if len(K) == 0:
            return 0.0, 0.0, 0.0
        tau = np.maximum(exp_day - day, 1e-6) / 252.0
        sig = vols(S, v, K)
        c = bsm_price(S, K, tau, 0.0, sig, 0.0, "call")
        p = bsm_price(S, K, tau, 0.0, sig, 0.0, "put")
        g = bsm_greeks(S, K, tau, 0.0, sig, 0.0, "call")
        delta = np.where(is_call, g["delta"], g["delta"] - 1.0)
        val = np.where(is_call, c, p)
        return float(np.sum(qty * val)), float(np.sum(qty * delta)), float(np.sum(qty * g["vega"]) / 100.0)

    for d in range(n_days - 1):
        S, v = spot[d], vix[d]
        _, _, vega_inv = book_value(S, v, d)
        edge = 0.0
        new_K, new_call, new_qty = [], [], []
        for _ in range(trades_per_day):
            m = rng.uniform(0.9, 1.05)
            strike = round(S * m / 5.0) * 5.0
            call = m > 1.0 if rng.random() < 0.7 else rng.random() < 0.5
            client_buys = rng.random() < (flow_put_share if not call else 1.0 - flow_put_share)
            sig = float(vols(S, v, np.array([strike]))[0])
            vega = float(bsm_greeks(S, strike, tenor_days / 252.0, 0.0, sig)["vega"]) / 100.0
            shift_vol = -skew_per_vega * vega_inv
            client_cost_vol = half_width_vol + (shift_vol if client_buys else -shift_vol)
            if rng.random() < math.exp(-kappa_vol * max(client_cost_vol, 0.0)):
                q = -size if client_buys else size
                new_K.append(strike)
                new_call.append(call)
                new_qty.append(q)
                edge += abs(q) * vega * 100.0 * half_width_vol + (-q) * vega * 100.0 * shift_vol
                vega_inv += q * vega
        if new_K:
            K = np.concatenate([K, new_K])
            is_call = np.concatenate([is_call, new_call])
            qty = np.concatenate([qty, new_qty])
            exp_day = np.concatenate([exp_day, np.full(len(new_K), d + tenor_days)])
        v0, delta0, vega0 = book_value(S, v, d)
        hedge = -delta0
        S1, v1 = spot[d + 1], vix[d + 1]
        v1_val, _, _ = book_value(S1, v1, d + 1)
        expired = exp_day <= d + 1
        if expired.any():
            K, is_call, qty, exp_day = K[~expired], is_call[~expired], qty[~expired], exp_day[~expired]
        inventory_pnl = v1_val - v0 + hedge * (S1 - S)
        daily.append({"edge": edge, "inventory_pnl": inventory_pnl, "vega_inventory": vega0, "trades": len(new_K)})
    return daily
