import json
import math
import time
from pathlib import Path

import numpy as np

from edlab.formulas.black import black_price, bsm_price
from edlab.market.chain import build_slice
from edlab.data import RAW
from edlab.methods.american import alo_call, alo_put
from edlab.vol.conventions import atm_strike, de_americanize, strike_from_delta
from edlab.vol.implied import implied_vol_black
from edlab.vol.rational import implied_normalized, implied_vol_rational, normalized_call
from edlab.vol.svi import fit_svi

OUT = Path(__file__).resolve().parents[1] / "results"
SOFR = 0.0391


def solver_benchmark():
    rng = np.random.default_rng(1)
    cases = []
    while len(cases) < 20000:
        x = rng.uniform(-6, 6)
        s = math.exp(rng.uniform(math.log(0.005), math.log(5)))
        kind = "call" if rng.random() < 0.5 else "put"
        F, K, T = 100.0, 100.0 * math.exp(-x), 1.0
        p = float(black_price(F, K, T, s, 1.0, kind))
        intr = max((F - K) if kind == "call" else (K - F), 0.0)
        if p <= 0 or p - intr < 1e-10 * p or p < 1e-250:
            continue
        cases.append((p, F, K, T, kind, s))
    out = {}
    for name, fn in (("rational Householder (this doc)", implied_vol_rational), ("Newton in a bracket (doc 03)", implied_vol_black)):
        errs, its = [], []
        t0 = time.perf_counter()
        for p, F, K, T, kind, s in cases:
            v, it = fn(p, F, K, T, 1.0, kind, return_iterations=True)
            errs.append(abs(v - s) / s if np.isfinite(v) else np.nan)
            its.append(it)
        el = time.perf_counter() - t0
        errs, its = np.array(errs), np.array(its)
        out[name] = {"cases": len(cases), "failures": int(np.isnan(errs).sum()), "max_relative_error": float(np.nanmax(errs)),
                     "p99_relative_error": float(np.nanquantile(errs, 0.99)), "median_iterations": float(np.median(its)),
                     "share_within_3_iterations": float(np.mean(its <= 3)), "max_iterations": int(its.max()), "microseconds_per_call": 1e6 * el / len(cases)}
    return out


def slice_fit():
    T = 95 / 365
    s = build_slice(RAW / "spx_20261214_exp20270319.csv", T, "SPX2")
    w = np.maximum(s.ask_vol - s.bid_vol, 0.002)
    fit = fit_svi(s.k, s.total_variance, weights=1.0 / (2 * s.mid_vol * T * w) ** 2)
    return s, fit, T


def conventions(s, fit, T):
    F, df = s.forward, s.discount
    r = -math.log(df) / T
    S = 6988.5
    q = r - math.log(F / S) / T
    vol = lambda K: float(fit.implied_vol(math.log(K / F), T))
    atm = {d: {"strike": atm_strike(S, T, r, q, vol, d), "vol": vol(atm_strike(S, T, r, q, vol, d))} for d in ("spot", "forward", "dns", "dns-pa")}
    deltas = {}
    for conv in ("spot", "forward", "spot-pa", "forward-pa"):
        kp = strike_from_delta(-0.25, S, T, r, q, vol, "put", conv)
        kc = strike_from_delta(0.25, S, T, r, q, vol, "call", conv)
        deltas[conv] = {"put25_strike": kp, "put25_vol": vol(kp), "call25_strike": kc, "call25_vol": vol(kc), "rr25_vol_pts": 100 * (vol(kc) - vol(kp))}
    return {"spot": S, "forward": F, "rate": r, "dividend_yield": q, "atm": atm, "delta_25": deltas}


def de_american(s, fit, T):
    S, r, q = 702.6, SOFR, 0.012
    F = S * math.exp((r - q) * T)
    rows = []
    for m in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2):
        K = m * S
        vol = float(fit.implied_vol(math.log(K / F), T))
        kind = "put"
        am = alo_put(S, K, T, r, vol, q)[0]
        naive = implied_vol_rational(am, F, K, T, math.exp(-r * T), kind)
        v, eu = de_americanize(am, S, K, T, r, q, kind)
        rows.append({"strike_over_spot": m, "true_vol": vol, "american_put": am, "naive_european_iv": naive,
                     "naive_bias_vol_pts": 100 * (naive - vol), "de_americanized_vol": v, "error_after_de_americanization_vol_pts": 100 * (v - vol)})
    calls = []
    for m in (0.8, 0.9, 1.0):
        K = m * S
        vol = float(fit.implied_vol(math.log(K / F), T))
        am = alo_call(S, K, T, r, vol, q)[0]
        naive = implied_vol_rational(am, F, K, T, math.exp(-r * T), "call")
        calls.append({"strike_over_spot": m, "naive_bias_vol_pts": 100 * (naive - vol)})
    return {"spy_spot": S, "rate": r, "dividend_yield": q, "puts": rows, "calls_otm_puts_parity_side": calls}


def main():
    s, fit, T = slice_fit()
    summary = {"solver_benchmark": solver_benchmark(), "conventions_spx_march_2027": conventions(s, fit, T), "de_americanization_spy": de_american(s, fit, T)}
    (OUT / "e22_iv_conventions.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
