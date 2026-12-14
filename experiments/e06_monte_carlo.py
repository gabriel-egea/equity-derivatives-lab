import json
import math
import time
from pathlib import Path

import numpy as np

from edlab.formulas.barrier import barrier_price
from edlab.formulas.black import bsm_price
from edlab.methods.montecarlo import barrier_mc, european_mc
from edlab.vol.svi import SVI

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    e02 = json.loads((OUT / "e02_spx_implied_forward.json").read_text())
    svi = SVI(**json.loads((OUT / "e04_spx_svi.json").read_text())["params"])
    F, T, r, q = e02["implied_forward"], e02["expiry_years"], e02["implied_rate"], 0.012
    S = F * math.exp(-(r - q) * T)
    K, H = F, 0.8 * F
    atm_vol = float(svi.implied_vol(0.0, T))

    efficiency = {}
    ref = bsm_price(S, K, T, r, atm_vol, q, "put")
    for name, kw in {"plain": {}, "antithetic": {"antithetic": True}, "control variate": {"control": True},
                     "Sobol (randomized)": {"sobol": True}}.items():
        t0 = time.perf_counter()
        runs = [european_mc(S, K, T, r, atm_vol, q, "put", n_paths=2 ** 16, seed=s, **kw) for s in range(30)]
        dt = (time.perf_counter() - t0) / 30
        rmse = float(np.sqrt(np.mean([(x.price - ref) ** 2 for x in runs])))
        efficiency[name] = {"rmse": rmse, "ms_per_price": 1000 * dt}
    base = efficiency["plain"]["rmse"] ** 2 * efficiency["plain"]["ms_per_price"]
    for v in efficiency.values():
        v["speedup_at_equal_accuracy"] = base / (v["rmse"] ** 2 * v["ms_per_price"])

    vols = {"ATM vol": atm_vol, "vol at the barrier (80%)": float(svi.implied_vol(math.log(0.8), T)),
            "vol at 90%": float(svi.implied_vol(math.log(0.9), T))}
    barrier = {}
    for name, v in vols.items():
        cont = barrier_price(S, K, H, T, r, v, q, "put", "down-and-in")
        daily = barrier_mc(S, K, H, T, r, v, q, "put", "down-and-in", n_paths=400_000, n_steps=63, seed=1)
        barrier[name] = {"vol": v, "continuous_formula": cont, "daily_monitoring_mc": daily.price,
                         "daily_mc_std_error": daily.std_error, "vanilla_put": bsm_price(S, K, T, r, v, q, "put")}
    summary = {"spot": S, "forward": F, "rate": r, "dividend_yield": q, "T": T, "efficiency_atm_put": efficiency,
               "down_and_in_put_K100_H80": barrier}
    OUT.mkdir(exist_ok=True)
    (OUT / "e06_monte_carlo.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
