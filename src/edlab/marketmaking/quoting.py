import math

import numpy as np


def avellaneda_stoikov(mid, inventory, gamma, sigma, tau, kappa):
    reservation = mid - inventory * gamma * sigma ** 2 * tau
    spread = gamma * sigma ** 2 * tau + (2.0 / gamma) * math.log(1.0 + gamma / kappa)
    return reservation - spread / 2.0, reservation + spread / 2.0, reservation


def glft(mid, inventory, gamma, sigma, A, kappa):
    base = (1.0 / gamma) * math.log(1.0 + gamma / kappa)
    slope = math.sqrt(sigma ** 2 * gamma / (2.0 * A * kappa) * (1.0 + gamma / kappa) ** (1.0 + kappa / gamma))
    bid_depth = base + (2.0 * inventory + 1.0) / 2.0 * slope
    ask_depth = base - (2.0 * inventory - 1.0) / 2.0 * slope
    return mid - bid_depth, mid + ask_depth


def glosten_milgrom(v_low, v_high, prior_high, informed_share):
    mu, p = informed_share, prior_high
    buy_high = mu + (1.0 - mu) * 0.5
    buy_low = (1.0 - mu) * 0.5
    p_buy = p * buy_high + (1.0 - p) * buy_low
    post_buy = p * buy_high / p_buy
    p_sell = p * (1.0 - buy_high) + (1.0 - p) * (1.0 - buy_low)
    post_sell = p * (1.0 - buy_high) / p_sell
    ask = post_buy * v_high + (1.0 - post_buy) * v_low
    bid = post_sell * v_high + (1.0 - post_sell) * v_low
    return bid, ask, post_buy, post_sell


def microprice(bid, ask, bid_size, ask_size):
    return (bid * ask_size + ask * bid_size) / (bid_size + ask_size)


def order_imbalance(bid_size, ask_size):
    return (bid_size - ask_size) / (bid_size + ask_size)


def option_quote(theo, vega, half_width_vol, vega_inventory=0.0, skew_per_vega=0.0):
    shift = -skew_per_vega * vega_inventory
    mid = theo + vega * shift
    half = vega * half_width_vol
    return mid - half, mid + half


def box_rates(strikes, call_bid, call_ask, put_bid, put_ask, T, min_width=0.0):
    K = np.asarray(strikes, dtype=float)
    cb, ca, pb, pa = (np.asarray(x, dtype=float) for x in (call_bid, call_ask, put_bid, put_ask))
    ok = (cb > 0) & (pb > 0) & (ca >= cb) & (pa >= pb)
    K, cb, ca, pb, pa = K[ok], cb[ok], ca[ok], pb[ok], pa[ok]
    i, j = np.triu_indices(len(K), k=1)
    width = K[j] - K[i]
    keep = width >= min_width
    i, j, width = i[keep], j[keep], width[keep]
    buy_cost = ca[i] - cb[j] + pa[j] - pb[i]
    sell_proceeds = cb[i] - ca[j] + pb[j] - pa[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        lend = np.where(buy_cost > 0, -np.log(buy_cost / width) / T, np.nan)
        borrow = np.where(sell_proceeds > 0, -np.log(sell_proceeds / width) / T, np.nan)
    return {"k_low": K[i], "k_high": K[j], "width": width, "lend_rate": lend, "borrow_rate": borrow}


def american_call_early_exercise_before_dividend(strike, dividend, rate, time_to_expiry_after_div):
    return dividend > strike * (1.0 - math.exp(-rate * time_to_expiry_after_div))
