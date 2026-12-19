import json
import math
import time
from pathlib import Path

import numpy as np

from edlab.exotics.models import SSVISurface
from edlab.formulas.black import bsm_price
from edlab.formulas.dividends_bs import bos_vandermark, escrowed, haug_haug_lewis, strike_adjusted
from edlab.formulas.exotics import barone_adesi_whaley, bjerksund_stensland_2002
from edlab.methods.american import alo_put
from edlab.methods.pde import black_scholes_pde
from edlab.methods.trees import binomial
from edlab.methods.trees_adv import implied_tree_local_vol, implied_trinomial, tree_price, trinomial_amm, trinomial_plain
from edlab.vol.ssvi import SSVI

OUT = Path(__file__).resolve().parents[1] / "results"
RATE = 0.0456


def spy_exercise_before_ex_date():
    S, D, vol = 719.14, 2.337, 0.19
    rows = []
    for label, days, later in (("15 Jan 2027", 29, []), ("19 Mar 2027", 92, []), ("17 Jun 2027", 182, [(92 / 365, 1.9)])):
        T = days / 365
        boundary, detail = None, []
        for K in np.arange(300.0, 720.0, 5.0):
            hold = black_scholes_pde(S - D, K, T, RATE, vol, 0.0, "call", american=True, dividends=later, n_space=600, n_time=400).price
            if S - K >= hold:
                boundary = float(K)
            if K in (500.0, 600.0, 650.0, 680.0, 700.0):
                detail.append({"strike": float(K), "exercise_value": S - K, "hold_value_ex_dividend": hold})
        rows.append({"expiry": label, "highest_strike_worth_exercising": boundary,
                     "bound_from_interest_alone": D / (1 - math.exp(-RATE * T)), "examples": detail})
    return {"spy_close_17_dec_2026": S, "ex_dividend_18_dec_2026": D, "vol_assumed": vol, "rows": rows}


def dividend_methods():
    S, D, r, vol = 719.14, 1.9, RATE, 0.19
    out = []
    for T, divs in ((0.25, [(0.247, D)]), (1.0, [(0.247, D), (0.497, D), (0.75, D), (0.997, D)])):
        t, a = [x[0] for x in divs], [x[1] for x in divs]
        for K in (0.9 * S, S, 1.1 * S):
            exact = black_scholes_pde(S, K, T, r, vol, 0.0, "call", dividends=divs, n_space=1200, n_time=1200).price
            row = {"T": T, "strike_over_spot": K / S, "exact_pde": exact,
                   "escrowed": escrowed(S, K, T, r, vol, t, a) - exact, "strike_adjusted": strike_adjusted(S, K, T, r, vol, t, a) - exact,
                   "bos_vandermark": bos_vandermark(S, K, T, r, vol, t, a) - exact}
            if len(divs) == 1:
                row["haug_haug_lewis"] = haug_haug_lewis(S, K, T, r, vol, divs[0][0], D) - exact
            out.append(row)
    return out


def american_speed():
    S, r, q, T = 702.6, 0.0391, 0.012, 95 / 365
    rows = []
    for m, vol in ((0.9, 0.264), (1.0, 0.199), (1.1, 0.150)):
        K = m * S
        t0 = time.perf_counter()
        ref = black_scholes_pde(S, K, T, r, vol, q, "put", american=True, n_space=3000, n_time=3000).price
        t_ref = time.perf_counter() - t0
        res = {"moneyness": m, "reference_pde_3000": ref}
        for name, fn in (("ALO", lambda: alo_put(S, K, T, r, vol, q)[0]), ("PDE 400", lambda: black_scholes_pde(S, K, T, r, vol, q, "put", american=True, n_space=400, n_time=400).price),
                         ("LR tree 1001", lambda: binomial(S, K, T, r, vol, q, "put", american=True, N=1001, scheme="lr")),
                         ("trinomial 200", lambda: trinomial_plain(S, K, T, r, vol, q, N=200)), ("trinomial AMM 200", lambda: trinomial_amm(S, K, T, r, vol, q, N=200)),
                         ("BAW", lambda: barone_adesi_whaley(S, K, T, r, vol, q)), ("BS2002", lambda: bjerksund_stensland_2002(S, K, T, r, vol, q))):
            fn()
            t0 = time.perf_counter()
            v = fn()
            res[name] = {"error": float(v - ref), "ms": 1000 * (time.perf_counter() - t0)}
        rows.append(res)
    return rows


def implied_tree_spx():
    e16 = json.loads((OUT / "e16_spx_surface.json").read_text())
    ts = e16["term_structure"]
    p = e16["ssvi"]["params"]
    S0, r = 6988.5, ts[1]["implied_rate"]
    q = r - math.log(ts[1]["forward"] / S0) / ts[1]["years"]
    surf = SSVISurface(SSVI(p["rho"], p["eta"], p["gamma"]), [x["years"] for x in ts], [x["theta"] for x in e16["ssvi"]["slices"]], S0, r, q)
    call = lambda K, t: float(bsm_price(S0, K, t, r, float(surf.implied_vol(K, t)), q))
    put = lambda K, t: float(bsm_price(S0, K, t, r, float(surf.implied_vol(K, t)), q, "put"))
    T, N = ts[1]["years"], 40
    t0 = time.perf_counter()
    tr = implied_trinomial(S0, r, q, T, N, call, put, vol_guess=0.30)
    el = time.perf_counter() - t0
    last = tr["levels"][-1]
    ks = last[(last > 0.8 * S0) & (last < 1.15 * S0)]
    errs = [tree_price(tr, lambda s, K=K: np.maximum(s - K, 0), r) - call(K, T) for K in ks]
    n = 20
    s, lv = implied_tree_local_vol(tr)[n]
    t = n * tr["dt"]
    dup = surf.local_vol(s, t)
    sel = (s > 0.85 * S0) & (s < 1.1 * S0)
    return {"steps": N, "seconds": el, "max_repricing_error_at_node_strikes_80_115": float(np.max(np.abs(errs))),
            "overwritten_nodes_with_weight": int(sum(x[2] for x in tr["probs"])),
            "local_vol_at_t": t, "nodes": (s[sel] / S0).round(3).tolist(), "tree_local_vol": lv[sel].round(4).tolist(), "dupire_local_vol": np.asarray(dup)[sel].round(4).tolist(),
            "max_abs_diff_vol_pts": float(100 * np.max(np.abs(lv[sel] - np.asarray(dup)[sel])))}


def main():
    summary = {"spy_early_exercise_before_ex_dividend": spy_exercise_before_ex_date(), "discrete_dividend_approximations_spy": dividend_methods(),
               "american_methods_spy_puts": american_speed(), "implied_trinomial_spx": implied_tree_spx()}
    (OUT / "e21_dividends_american.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
