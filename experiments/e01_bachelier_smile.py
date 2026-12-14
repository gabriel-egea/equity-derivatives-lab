from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import brentq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.formulas.bachelier import bachelier_price
from edlab.formulas.black import black_price

OUT = Path(__file__).resolve().parents[1] / "results"
F, ATM_VOL = 100.0, 0.20
STRIKES = np.linspace(70, 130, 61)
EXPIRIES = {"1 week": 1 / 52, "3 months": 0.25, "1 year": 1.0}


def otm_kind(K):
    return "put" if K < F else "call"


def black_implied_vol(price, K, T):
    kind = otm_kind(K)
    with np.errstate(divide="ignore"):
        return brentq(lambda v: np.log(black_price(F, K, T, v, kind=kind)) - np.log(price), 1e-4, 5.0,
                      xtol=1e-14)


def normal_vol_matching_atm(T):
    target = black_price(F, F, T, ATM_VOL)
    return brentq(lambda v: bachelier_price(F, F, T, v) - target, 1e-6, 1e3, xtol=1e-14)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, T in EXPIRIES.items():
        nv = normal_vol_matching_atm(T)
        smile = np.array([black_implied_vol(bachelier_price(F, K, T, nv, kind=otm_kind(K)), K, T) for K in STRIKES])
        approx = np.where(np.isclose(STRIKES, F), nv / F, nv * np.log(F / STRIKES) / (F - np.where(np.isclose(STRIKES, F), 1, STRIKES)))
        ax.plot(STRIKES, 100 * smile, label=f"{label} (normal vol {nv:.2f})")
        for K in (80, 90, 100, 110, 120):
            i = int(np.argmin(abs(STRIKES - K)))
            rows.append((label, K, nv, smile[i], approx[i]))
        rr = 100 * (smile[np.argmin(abs(STRIKES - 90))] - smile[np.argmin(abs(STRIKES - 110))])
        rows.append((label, "90-110 skew (vol pts)", nv, rr, float("nan")))
    ax.axhline(100 * ATM_VOL, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("Strike (forward = 100)")
    ax.set_ylabel("Black implied vol (%)")
    ax.set_title("Flat normal vol seen through Black-Scholes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "e01_bachelier_smile.png", dpi=130)
    with open(OUT / "e01_bachelier_smile.csv", "w") as fh:
        fh.write("expiry,strike,normal_vol,black_vol,approx_black_vol\n")
        for r in rows:
            fh.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
