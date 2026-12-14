import json
import math
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.formulas.black import bsm_price
from edlab.methods.trees import binomial, binomial_richardson, trinomial
from edlab.vol.svi import SVI

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
S, K, T, r, vol, q = 100.0, 105.0, 0.75, 0.05, 0.25, 0.02
REF = bsm_price(S, K, T, r, vol, q, "call")
NS = [25, 50, 100, 200, 400, 800, 1600]


def odd(n):
    return n | 1


METHODS = {
    "CRR": lambda n: binomial(S, K, T, r, vol, q, N=n, scheme="crr"),
    "Jarrow-Rudd": lambda n: binomial(S, K, T, r, vol, q, N=n, scheme="jr"),
    "Tian": lambda n: binomial(S, K, T, r, vol, q, N=n, scheme="tian"),
    "Leisen-Reimer": lambda n: binomial(S, K, T, r, vol, q, N=odd(n), scheme="lr"),
    "CRR + BBS": lambda n: binomial(S, K, T, r, vol, q, N=n, scheme="crr", smoothing=True),
    "CRR + BBS + Richardson": lambda n: binomial_richardson(S, K, T, r, vol, q, N=n // 2, scheme="crr"),
    "Trinomial": lambda n: trinomial(S, K, T, r, vol, q, N=n),
}


def convergence():
    table = {}
    for name, f in METHODS.items():
        errs, times = [], []
        for n in NS:
            t0 = time.perf_counter()
            v = f(n)
            times.append(time.perf_counter() - t0)
            errs.append(abs(v - REF))
        slope = float(np.polyfit(np.log(NS[2:]), np.log(np.maximum(errs[2:], 1e-16)), 1)[0])
        table[name] = {"errors": errs, "seconds": times, "fitted_order": -slope}
    return table


def spx_early_exercise():
    e04 = json.loads((OUT / "e04_spx_svi.json").read_text())
    svi = SVI(**e04["params"])
    e02 = json.loads((OUT / "e02_spx_implied_forward.json").read_text())
    F, Tm, rm = e02["implied_forward"], e02["expiry_years"], e02["implied_rate"]
    rows = []
    for qm in (0.012,):
        Sm = F * math.exp(-(rm - qm) * Tm)
        for m in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3):
            Km = m * F
            v = float(svi.implied_vol(math.log(m), Tm))
            eu = binomial(Sm, Km, Tm, rm, v, qm, "put", False, 1001, "lr")
            am = binomial_richardson(Sm, Km, Tm, rm, v, qm, "put", True, 1000, "lr")
            rows.append({"strike_over_forward": m, "strike": Km, "vol": v, "european": eu, "american": am,
                         "premium_pts": am - eu, "premium_pct": 100 * (am - eu) / eu})
    return {"spot_used": F * math.exp(-(rm - 0.012) * Tm), "rate": rm, "dividend_yield": 0.012, "rows": rows}


def main():
    OUT.mkdir(exist_ok=True)
    conv = convergence()
    ee = spx_early_exercise()
    (OUT / "e05_trees.json").write_text(json.dumps({"reference": REF, "N": NS, "convergence": conv, "spx_early_exercise": ee}, indent=2))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, d in conv.items():
        ax.loglog(NS, np.maximum(d["errors"], 1e-12), marker="o", ms=3, label=f"{name} (order {d['fitted_order']:.1f})")
    ax.set_xlabel("time steps N")
    ax.set_ylabel("|tree − Black-Scholes|")
    ax.set_title("Convergence of lattice methods, European call")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "e05_trees.png", dpi=130)
    for name, d in conv.items():
        print(f"{name:24s} order {d['fitted_order']:.2f}  err@400 {d['errors'][4]:.2e}  err@1600 {d['errors'][6]:.2e}  t@1600 {1000*d['seconds'][6]:.1f} ms")
    print("spot used", ee["spot_used"])
    for row in ee["rows"]:
        print(row)


if __name__ == "__main__":
    main()
