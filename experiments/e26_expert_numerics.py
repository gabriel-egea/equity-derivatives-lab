import json
import math
import time
import warnings
from pathlib import Path

import numpy as np

from edlab.exotics.models import simulate_bates
from edlab.methods.aad import asian_mc_aad, asian_mc_price
from edlab.methods.broadie_kaya import broadie_kaya_terminal, heston_euler_terminal
from edlab.methods.fourier import carr_madan_fft, carr_madan_frft, cf_heston, cos_price
from edlab.methods.heston_adi import HestonADI
from edlab.methods.pde import black_scholes_pde

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
E16 = json.loads((OUT / "e16_spx_surface.json").read_text())
H = E16["heston_joint_calibration"]["params"]
S0 = 6988.5


def american_spy():
    S, K, T, r, vol = 727.39, 730.0, 1.0, 0.045, 0.18
    divs = [(0.25, 2.0), (0.5, 1.95), (0.75, 1.95), (0.997, 2.35)]
    ref = black_scholes_pde(S, K, T, r, vol, 0.0, "put", american=True, n_space=3200, n_time=1600, dividends=divs, american_method="brennan_schwartz").price
    rows = []
    for n_s, n_t in ((100, 50), (200, 100), (400, 200), (800, 400)):
        row = {"n_space": n_s, "n_time": n_t}
        for m in ("penalty", "brennan_schwartz", "ikonen_toivanen", "psor"):
            if m == "psor" and n_s > 400:
                continue
            t0 = time.perf_counter()
            p = black_scholes_pde(S, K, T, r, vol, 0.0, "put", american=True, n_space=n_s, n_time=n_t, dividends=divs, american_method=m).price
            row[m] = {"error": p - ref, "ms": 1000 * (time.perf_counter() - t0)}
        rows.append(row)
    euro = black_scholes_pde(S, K, T, r, vol, 0.0, "put", american=False, n_space=3200, n_time=1600, dividends=divs).price
    return {"spot": S, "strike": K, "vol": vol, "rate": r, "dividends": divs, "reference_price": ref, "european_price": euro,
            "early_exercise_premium": ref - euro, "grid": rows}


def heston_adi_spx():
    T_list = [(95 / 365, "19 Mar 2027"), (368 / 365, "17 Dec 2027")]
    r = 0.045
    rows = []
    for T, label in T_list:
        F = S0 * math.exp(r * T)
        Ks = np.array([0.9 * S0, S0, 1.1 * S0])
        phi = cf_heston(H["kappa"], H["theta"], H["xi"], H["rho"], H["v0"], T)
        ref = cos_price(phi, F, Ks, T, math.exp(-r * T), N=4096)
        for scheme in ("douglas", "cs", "mcs", "hv"):
            for m1, m2, n in ((50, 25, 25), (100, 50, 50), (200, 100, 100)):
                errs = []
                t0 = time.perf_counter()
                for K in Ks:
                    h = HestonADI(K, T, r, 0.0, H["kappa"], H["theta"], H["xi"], H["rho"], m1=m1, m2=m2)
                    h.solve(n, scheme)
                    errs.append(h.price(S0, H["v0"]))
                el = time.perf_counter() - t0
                rows.append({"expiry": label, "scheme": scheme, "grid": [m1, m2, n], "max_abs_error_dollars": float(np.max(np.abs(np.array(errs) - ref))),
                             "max_rel_error": float(np.max(np.abs(np.array(errs) - ref) / ref)), "seconds_3_strikes": el})
    h = HestonADI(S0, 368 / 365, r, 0.0, H["kappa"], H["theta"], H["xi"], H["rho"], m1=200, m2=100)
    h.solve(100, "hv")
    g = h.greeks(S0, H["v0"])
    return {"params": H, "rows": rows, "atm_1y_greeks_hv_200x100": g}


def broadie_kaya_spx():
    T, r = 368 / 365, 0.045
    F = S0 * math.exp(r * T)
    Ks = np.array([0.8 * S0, S0, 1.1 * S0])
    df = math.exp(-r * T)
    phi = cf_heston(H["kappa"], H["theta"], H["xi"], H["rho"], H["v0"], T)
    calls = cos_price(phi, F, Ks, T, df, N=4096)
    ref = np.where(Ks < F, calls - df * (F - Ks), calls)

    def prices(ST):
        ST = ST * F / S0 if abs(ST.mean() / S0 - 1) < 0.5 else ST
        pay = np.where(Ks[None, :] < F, np.maximum(Ks[None, :] - ST[:, None], 0), np.maximum(ST[:, None] - Ks[None, :], 0)) * df
        return pay.mean(axis=0), pay.std(axis=0) / math.sqrt(len(ST))

    out = []
    t0 = time.perf_counter()
    ST, _, _ = broadie_kaya_terminal(S0, T, 0.0, 0.0, H["kappa"], H["theta"], H["xi"], H["rho"], H["v0"], n_paths=40_000, seed=7)
    tb = time.perf_counter() - t0
    p, se = prices(ST)
    out.append({"scheme": "Broadie-Kaya exact", "paths": 40000, "seconds": tb, "bias_over_se": ((p - ref) / se).tolist(), "bias_dollars": (p - ref).tolist(), "se": se.tolist()})
    for steps in (12, 52, 252):
        t0 = time.perf_counter()
        ST = heston_euler_terminal(S0, T, 0.0, 0.0, H["kappa"], H["theta"], H["xi"], H["rho"], H["v0"], steps, 200_000, seed=8)
        te = time.perf_counter() - t0
        p, se = prices(ST)
        out.append({"scheme": f"Euler full truncation, {steps} steps", "paths": 200000, "seconds": te, "bias_over_se": ((p - ref) / se).tolist(), "bias_dollars": (p - ref).tolist(), "se": se.tolist()})
    for steps in (4, 12, 52):
        grid = np.linspace(0, T, steps + 1)
        t0 = time.perf_counter()
        ST = simulate_bates(S0, 0.0, 0.0, H["kappa"], H["theta"], H["xi"], H["rho"], H["v0"], grid, 200_000, seed=9)[:, -1]
        tq = time.perf_counter() - t0
        p, se = prices(ST)
        out.append({"scheme": f"Andersen QE, {steps} steps", "paths": 200000, "seconds": tq, "bias_over_se": ((p - ref) / se).tolist(), "bias_dollars": (p - ref).tolist(), "se": se.tolist()})
    return {"strikes": Ks.tolist(), "reference": ref.tolist(), "feller_ratio": H["feller_ratio"], "rows": out}


def aad_spx():
    from edlab.market.chain import build_slice
    from edlab.vol.svi import fit_svi
    raw = ROOT / "data" / "raw"
    names = [("spx_20261214_exp20270115.csv", 32), ("spx_20261214_exp20270319.csv", 95), ("spx_20261214_exp20270617.csv", 185), ("spx_20261214_exp20271217.csv", 368)]
    T, w = [], []
    for n, d in names:
        s = build_slice(raw / n, d / 365, "SPX2", min_moneyness=0.6, max_moneyness=1.3)
        f = fit_svi(s.k, s.total_variance)
        T.append(s.expiry)
        w.append(float(f.total_variance(0.0)))
    months = np.arange(1, 13) / 12
    wm = np.interp(months, np.concatenate([[0], T]), np.concatenate([[0], w]))
    fwd_vol = np.sqrt(np.diff(np.concatenate([[0], wm])) * 12)
    sb = np.repeat(np.arange(12), 21)
    dt = 1 / 252
    r, q = 0.045, 0.012
    n = 100_000
    t0 = time.perf_counter()
    p, g = asian_mc_aad(S0, r, q, fwd_vol, sb, dt, S0, n, seed=3, fixing_every=21)
    t_aad = time.perf_counter() - t0
    t0 = time.perf_counter()
    base = asian_mc_price(S0, r, q, fwd_vol, sb, dt, S0, n, seed=3, fixing_every=21)
    t_one = time.perf_counter() - t0
    t0 = time.perf_counter()
    fd = []
    for i in range(12):
        up, dn = fwd_vol.copy(), fwd_vol.copy()
        up[i] += 1e-4
        dn[i] -= 1e-4
        fd.append((asian_mc_price(S0, r, q, up, sb, dt, S0, n, seed=3, fixing_every=21) - asian_mc_price(S0, r, q, dn, sb, dt, S0, n, seed=3, fixing_every=21)) / 2e-4)
    t_fd = time.perf_counter() - t0
    fd = np.array(fd)
    return {"forward_atm_vols_by_month": fwd_vol.tolist(), "price": p, "price_check": base, "delta": g["delta"], "rho": g["rho"], "dq": g["dq"],
            "bucket_vegas_per_vol_point": (g["bucket_vegas"] / 100).tolist(), "total_vega_per_vol_point": float(g["bucket_vegas"].sum() / 100),
            "max_rel_diff_vs_central_bumps": float(np.max(np.abs(fd - g["bucket_vegas"]) / np.abs(fd))),
            "seconds_one_price": t_one, "seconds_aad_all_15_greeks": t_aad, "seconds_bumps_12_vegas": t_fd, "aad_cost_in_prices": t_aad / t_one}


def fft_spx():
    from edlab.market.chain import build_slice
    raw = ROOT / "data" / "raw"
    s = build_slice(raw / "spx_20261214_exp20271217.csv", 368 / 365, "SPX2", min_moneyness=0.6, max_moneyness=1.3)
    T, F, DF = s.expiry, s.forward, s.discount
    phi = cf_heston(H["kappa"], H["theta"], H["xi"], H["rho"], H["v0"], T)
    ref = cos_price(phi, F, s.strikes, T, DF, N=8192)
    out = []
    for name, fn in (("COS N=256", lambda: cos_price(phi, F, s.strikes, T, DF, N=256)),
                     ("FFT N=4096", lambda: np.interp(np.log(s.strikes), *map(np.log, [carr_madan_fft(phi, F, T, DF, N=4096, eta=0.25)[0]]), carr_madan_fft(phi, F, T, DF, N=4096, eta=0.25)[1])),
                     ("FFT N=256", lambda: np.interp(np.log(s.strikes), np.log(carr_madan_fft(phi, F, T, DF, N=256, eta=0.25)[0]), carr_madan_fft(phi, F, T, DF, N=256, eta=0.25)[1])),
                     ("FRFT N=256", lambda: np.interp(np.log(s.strikes), np.log(carr_madan_frft(phi, F, T, DF, N=256, eta=0.25, k_min=math.log(0.55), k_max=math.log(1.35))[0]),
                                                      carr_madan_frft(phi, F, T, DF, N=256, eta=0.25, k_min=math.log(0.55), k_max=math.log(1.35))[1])),
                     ("FRFT N=128", lambda: np.interp(np.log(s.strikes), np.log(carr_madan_frft(phi, F, T, DF, N=128, eta=0.25, k_min=math.log(0.55), k_max=math.log(1.35))[0]),
                                                      carr_madan_frft(phi, F, T, DF, N=128, eta=0.25, k_min=math.log(0.55), k_max=math.log(1.35))[1]))):
        t0 = time.perf_counter()
        for _ in range(20):
            v = fn()
        el = (time.perf_counter() - t0) / 20
        out.append({"method": name, "max_abs_error_dollars": float(np.max(np.abs(v - ref))), "ms_per_slice": 1000 * el})
    return {"strikes": int(len(s.strikes)), "rows": out}


def main():
    res = {"american_spy_put": american_spy(), "heston_adi": heston_adi_spx(), "broadie_kaya": broadie_kaya_spx(), "aad": aad_spx(), "fractional_fft": fft_spx()}
    (OUT / "e26_expert_numerics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
