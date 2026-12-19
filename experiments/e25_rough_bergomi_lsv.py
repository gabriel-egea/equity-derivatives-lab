import datetime as dt
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from edlab.data import align, load_series
from edlab.exotics.models import simulate_bates
from edlab.market.chain import build_slice
from edlab.models.heston_term import fit_heston_term, heston_expected_variance, stability_report
from edlab.models.localvol import SliceSurface, simulate_local_vol_curve
from edlab.models.lsv import forward_start_vols, simulate_lsv
from edlab.models.rough import forward_variance_from_term, simulate_bergomi2f, volterra_hybrid
from edlab.vol.rational import implied_vol_rational
from edlab.vol.smoothing import fit_svi_arbitrage_free
from edlab.vol.svi import fit_svi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
TODAY = dt.date(2026, 12, 14)
S0 = 6988.5
N_PATHS = 24_000
CHAINS = (("spx_20261214_exp20270115.csv", dt.date(2027, 1, 15), "15 Jan 2027"), ("spx_20261214_exp20270319.csv", dt.date(2027, 3, 19), "19 Mar 2027"),
          ("spx_20261214_exp20270617.csv", dt.date(2027, 6, 17), "17 Jun 2027"), ("spx_20261214_exp20271217.csv", dt.date(2027, 12, 17), "17 Dec 2027"))
REL = np.array([0.85, 0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1])


def weights(s):
    width = np.maximum(s.ask_vol - s.bid_vol, 0.002)
    return 1.0 / (2.0 * s.mid_vol * s.expiry * width) ** 2


def load():
    sl = []
    for name, exp, label in CHAINS:
        s = build_slice(RAW / name, (exp - TODAY).days / 365.0, "SPX2", min_moneyness=0.6, max_moneyness=1.3)
        f = fit_svi(s.k, s.total_variance, weights=weights(s))
        af = fit_svi_arbitrage_free(s.k, s.total_variance, weights=weights(s), x0=(f.a, f.b, f.rho, f.m, f.sigma))
        sl.append((label, exp, s, af))
    return sl


def variance_swap(svi, T):
    k = np.linspace(-4.0, 2.0, 6001)
    w = svi.total_variance(k)
    from edlab.formulas.black import black_price
    x = np.exp(k)
    put = black_price(1.0, x, T, np.sqrt(w / T), 1.0, "put")
    call = black_price(1.0, x, T, np.sqrt(w / T), 1.0, "call")
    otm = np.where(k < 0, put, call)
    return float(2.0 / T * np.trapezoid(otm / x, k))


def iv_rel(ST_rel, T, rel=REL):
    out = []
    for k in rel:
        if k < 1:
            out.append(implied_vol_rational(max(np.mean(np.maximum(k - ST_rel, 0.0)), 1e-14), 1.0, k, T, kind="put"))
        else:
            out.append(implied_vol_rational(max(np.mean(np.maximum(ST_rel - k, 0.0)), 1e-14), 1.0, k, T))
    return np.array(out)


def market_targets(sl):
    return [np.asarray(f.implied_vol(np.log(REL), s.expiry)) for _, _, s, f in sl]


def atm_skew(vols, rel=REL):
    i, j = list(rel).index(0.975), list(rel).index(1.025)
    return float((vols[j] - vols[i]) / math.log(rel[j] / rel[i]))


class RoughEngine:
    def __init__(self, xi0, T, n_steps, n_paths, seed):
        self.xi0, self.T, self.n, self.np, self.seed = xi0, T, n_steps, n_paths, seed
        self.dt = T / n_steps
        self.t = np.linspace(0, T, n_steps + 1)
        self.cache = {}

    def prepare(self, H):
        rng = np.random.default_rng(self.seed)
        Y, dW1 = volterra_hybrid(self.np, self.n, self.dt, H, rng)
        dW2 = rng.standard_normal((self.np, self.n)) * math.sqrt(self.dt)
        self.cache = {"H": H, "Y": Y, "dW1": dW1, "dW2": dW2}

    def terminal(self, eta, rho, idx):
        c = self.cache
        H = c["H"]
        V = self.xi0(self.t)[None, :-1] * np.exp(eta * c["Y"][:, :-1] - 0.5 * eta ** 2 * self.t[None, :-1] ** (2 * H))
        dB = rho * c["dW1"] + math.sqrt(1 - rho ** 2) * c["dW2"]
        logS = np.cumsum(np.sqrt(V) * dB - 0.5 * V * self.dt, axis=1)
        out = []
        for i in idx:
            r = np.exp(logS[:, i - 1])
            out.append(r / r.mean())
        return out


def calibrate_rough(sl, xi0, targets):
    T_last = sl[-1][2].expiry
    eng = RoughEngine(xi0, T_last, 368, N_PATHS, seed=31)
    idx = [max(1, int(round(s.expiry / eng.dt))) for _, _, s, _ in sl]
    rows = []
    t0 = time.perf_counter()
    for H in (0.03, 0.06, 0.1, 0.15, 0.25):
        eng.prepare(H)

        def resid(p):
            outs = eng.terminal(p[0], p[1], idx)
            r = []
            for ST, (_, _, s, _), tg in zip(outs, sl, targets):
                r.append(100 * (iv_rel(ST, s.expiry) - tg))
            r = np.concatenate(r)
            return np.where(np.isfinite(r), r, 50.0)

        res = least_squares(resid, [1.5, -0.8], bounds=([0.05, -0.999], [6.0, 0.0]), diff_step=1e-3, max_nfev=60)
        rows.append({"H": H, "eta": float(res.x[0]), "rho": float(res.x[1]), "rmse_vol_pts": float(np.sqrt(np.mean(res.fun ** 2)))})
    best = min(rows, key=lambda r: r["rmse_vol_pts"])
    eng.prepare(best["H"])
    outs = eng.terminal(best["eta"], best["rho"], idx)
    per = []
    for ST, (label, _, s, _), tg in zip(outs, sl, targets):
        v = iv_rel(ST, s.expiry)
        per.append({"expiry": label, "rmse_vol_pts": float(100 * np.sqrt(np.mean((v - tg) ** 2))), "atm_skew_model": atm_skew(v), "atm_skew_market": atm_skew(tg)})
    return {"grid_over_H": rows, "best": best, "slices": per, "seconds": time.perf_counter() - t0}, eng


def calibrate_bergomi(sl, xi0, targets):
    T_last = sl[-1][2].expiry
    n = 368
    dt_ = T_last / n
    idx = [max(1, int(round(s.expiry / dt_))) for _, _, s, _ in sl]
    fixed = {"theta": 0.25, "k1": 8.0, "k2": 0.35, "rho_xy": 0.7}

    def run(p):
        t, S = simulate_bergomi2f(1.0, xi0, T_last, n, N_PATHS, p[0], fixed["theta"], fixed["k1"], fixed["k2"], fixed["rho_xy"], p[1], p[1], seed=41)
        return [S[:, i] / S[:, i].mean() for i in idx]

    def resid(p):
        r = []
        for ST, (_, _, s, _), tg in zip(run(p), sl, targets):
            r.append(100 * (iv_rel(ST, s.expiry) - tg))
        r = np.concatenate(r)
        return np.where(np.isfinite(r), r, 50.0)

    t0 = time.perf_counter()
    res = least_squares(resid, [3.0, -0.7], bounds=([0.1, -0.99], [12.0, 0.0]), diff_step=1e-3, max_nfev=40)
    per = []
    for ST, (label, _, s, _), tg in zip(run(res.x), sl, targets):
        v = iv_rel(ST, s.expiry)
        per.append({"expiry": label, "rmse_vol_pts": float(100 * np.sqrt(np.mean((v - tg) ** 2))), "atm_skew_model": atm_skew(v), "atm_skew_market": atm_skew(tg)})
    return {"fixed": fixed, "omega": float(res.x[0]), "rho_s": float(res.x[1]), "rmse_vol_pts": float(np.sqrt(np.mean(res.fun ** 2))),
            "slices": per, "seconds": time.perf_counter() - t0}, res.x, fixed


def heston_section(sl, targets):
    e16 = json.loads((OUT / "e16_spx_surface.json").read_text())
    h = e16["heston_joint_calibration"]["params"]
    T_last = sl[-1][2].expiry
    grid = np.linspace(0, T_last, 369)
    S = simulate_bates(1.0, 0.0, 0.0, h["kappa"], h["theta"], h["xi"], h["rho"], h["v0"], grid, N_PATHS, seed=51)
    per = []
    for (label, _, s, _), tg in zip(sl, targets):
        i = int(np.argmin(np.abs(grid - s.expiry)))
        v = iv_rel(S[:, i] / S[:, i].mean(), s.expiry)
        per.append({"expiry": label, "rmse_vol_pts": float(100 * np.sqrt(np.mean((v - tg) ** 2))), "atm_skew_model": atm_skew(v), "atm_skew_market": atm_skew(tg)})
    return h, grid, S, per


def forward_smiles(sl, surf, xi0, rough, eng, berg_x, fixed, h):
    T1, T2 = 0.5, 1.0
    grid = np.linspace(0, T2, 253)
    rel = np.array([0.85, 0.9, 0.95, 1.0, 1.05, 1.1])
    res = {}
    lvp = simulate_local_vol_curve(surf, grid, 60_000, seed=61)
    res["local vol"] = forward_start_vols(lvp, grid, T1, T2, rel)
    for lam in (0.5, 1.0):
        p = simulate_lsv(surf, h["kappa"], h["theta"], lam * h["xi"], h["rho"], h["v0"], grid, 60_000, seed=62)
        res[f"LSV (mixing {lam:.1f})"] = forward_start_vols(p, grid, T1, T2, rel)
        if lam == 1.0:
            lsv_paths = p
    hb = simulate_bates(S0, 0.0, 0.0, h["kappa"], h["theta"], h["xi"], h["rho"], h["v0"], grid, 60_000, seed=63)
    res["Heston"] = forward_start_vols(hb, grid, T1, T2, rel)
    from edlab.models.rough import simulate_rbergomi
    t, Sr, _ = simulate_rbergomi(S0, xi0, rough["H"], rough["eta"], rough["rho"], T2, 252, 40_000, seed=64)
    res["rough Bergomi"] = forward_start_vols(Sr, t, T1, T2, rel)
    t, Sb = simulate_bergomi2f(S0, xi0, T2, 252, 40_000, berg_x[0], fixed["theta"], fixed["k1"], fixed["k2"], fixed["rho_xy"], berg_x[1], berg_x[1], seed=65)
    res["Bergomi 2F"] = forward_start_vols(Sb, t, T1, T2, rel)
    spot6m = np.asarray(sl[2][3].implied_vol(np.log(rel), sl[2][2].expiry))
    res["today's 6-month smile (Jun 2027 SVI)"] = spot6m
    out = {}
    for name, v in res.items():
        out[name] = {"vols": [float(x) for x in v], "skew_90_110_vol_pts": float(100 * (v[1] - v[5])), "atm": float(v[3])}
    lsv_check = []
    for label, _, s, f in sl:
        i = int(np.argmin(np.abs(grid - s.expiry))) if s.expiry <= T2 else None
        if i is None:
            continue
        ST = lsv_paths[:, i] / lsv_paths[:, i].mean()
        v = iv_rel(ST, grid[i])
        tg = np.asarray(surf.implied_vol(REL * float(surf.forward(grid[i])), grid[i]))
        lsv_check.append({"expiry": label, "lsv_vs_surface_rmse_vol_pts": float(100 * np.sqrt(np.mean((v - tg) ** 2)))})
    return {"T1": T1, "T2": T2, "relative_strikes": rel.tolist(), "models": out, "lsv_mixing1_reprices_surface": lsv_check}, res, rel


def heston_stability():
    names = ["vix9d_daily", "vix_daily", "vix3m_daily", "vix6m_daily"]
    series = [load_series(n) for n in names]
    al = align(*series)
    d = al[0]
    V = np.vstack([(np.asarray(x) / 100.0) ** 2 for x in al[1:]]).T
    T = np.array([9, 30, 91, 182]) / 365.0
    rows = []
    prev = None
    for i in range(len(d)):
        p = fit_heston_term(T, V[i], x0=prev)
        rows.append(p)
        prev = (p["kappa"], p["theta"], p["v0"])
    kap = np.array([r["kappa"] for r in rows])
    th = np.array([r["theta"] for r in rows])
    v0 = np.array([r["v0"] for r in rows])
    err = np.array([r["rmse_rel"] for r in rows])
    idx = [i for i, x in enumerate(d) if str(x) in ("2026-12-14", "20261214")]
    snap = rows[idx[0]] if idx else None
    inv = V[:, 0] > V[:, 3]
    return {"days": int(len(d)), "first": str(d[0]), "last": str(d[-1]), "kappa": stability_report(kap, 0.05, 30.0), "theta_vol": stability_report(np.sqrt(th)),
            "v0_vol": stability_report(np.sqrt(v0)), "median_fit_rmse_rel": float(np.median(err)), "p90_fit_rmse_rel": float(np.quantile(err, 0.9)),
            "kappa_when_inverted": float(np.median(kap[inv])), "kappa_when_contango": float(np.median(kap[~inv])), "share_inverted": float(inv.mean()),
            "fit_14dec2026": snap, "vix_term_14dec2026": V[idx[0]].tolist() if idx else None,
            "series": {"dates": [str(x) for x in d], "kappa": kap.tolist(), "theta": th.tolist(), "v0": v0.tolist()}}


def figures(fwd_res, rel, stab, sl, rough, berg, hes):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, v in fwd_res.items():
        ax[0].plot(rel, 100 * np.asarray(v), "k--" if name.startswith("today") else "-", label=name)
    ax[0].set_xlabel("forward strike K / S(6m)")
    ax[0].set_ylabel("implied vol (%)")
    ax[0].set_title("Forward smile 6m into 1y vs today's 6m smile")
    ax[0].legend(fontsize=7)
    T = [s.expiry for _, _, s, _ in sl]
    ax[1].loglog(T, [-r["atm_skew_market"] for r in rough["slices"]], "ko-", label="market (SVI)")
    ax[1].loglog(T, [-r["atm_skew_model"] for r in rough["slices"]], "s-", label=f"rough Bergomi H={rough['best']['H']}")
    ax[1].loglog(T, [-r["atm_skew_model"] for r in berg["slices"]], "^-", label="Bergomi 2F")
    ax[1].loglog(T, [-r["atm_skew_model"] for r in hes], "v-", label="Heston (doc 16)")
    ax[1].set_xlabel("maturity (years)")
    ax[1].set_ylabel("|ATM skew| dσ/dk")
    ax[1].legend(fontsize=8)
    ax[1].set_title("ATM skew term structure")
    s = stab["series"]
    dd = np.array([np.datetime64(x[:10]) if "-" in x else np.datetime64(f"{x[:4]}-{x[4:6]}-{x[6:8]}") for x in s["dates"]])
    ax[2].plot(dd, s["kappa"], lw=0.5, label="κ")
    ax[2].set_yscale("log")
    ax2 = ax[2].twinx()
    ax2.plot(dd, 100 * np.sqrt(s["theta"]), "r", lw=0.5, label="√θ (%)")
    ax[2].set_title("Heston κ and √θ fitted daily to the VIX term structure")
    ax[2].set_ylabel("κ (log scale)")
    ax2.set_ylabel("√θ (%)")
    fig.tight_layout()
    fig.savefig(OUT / "e25_rough_bergomi_lsv.png", dpi=110)
    plt.close(fig)


def main():
    sl = load()
    surf = SliceSurface(S0, [s.expiry for _, _, s, _ in sl], [f for *_, f in sl], [s.forward for _, _, s, _ in sl], [s.discount for _, _, s, _ in sl])
    vs = [variance_swap(f, s.expiry) for _, _, s, f in sl]
    xi0 = forward_variance_from_term([s.expiry for _, _, s, _ in sl], [v * s.expiry for v, (_, _, s, _) in zip(vs, sl)])
    fwdvar = {"variance_swap_vols": {l: math.sqrt(v) for v, (l, *_) in zip(vs, sl)},
              "atm_vols": {l: float(f.implied_vol(0.0, s.expiry)) for l, _, s, f in sl},
              "forward_variance_vols": [float(math.sqrt(xi0(np.array([s.expiry - 1e-9]))[0])) for _, _, s, _ in sl]}
    targets = market_targets(sl)
    rough, eng = calibrate_rough(sl, xi0, targets)
    print("rough", rough["best"], flush=True)
    berg, bx, fixed = calibrate_bergomi(sl, xi0, targets)
    print("bergomi", berg["omega"], berg["rho_s"], berg["rmse_vol_pts"], flush=True)
    h, _, _, hes = heston_section(sl, targets)
    fwd, fwd_res, rel = forward_smiles(sl, surf, xi0, rough["best"], eng, bx, fixed, h)
    stab = heston_stability()
    T = np.array([s.expiry for _, _, s, _ in sl])
    sk = np.abs([r["atm_skew_market"] for r in rough["slices"]])
    def slope(vals):
        return float(np.polyfit(np.log(T), np.log(np.abs(vals)), 1)[0])
    exps = {"market": slope(sk), "rough Bergomi": slope([r["atm_skew_model"] for r in rough["slices"]]),
            "Bergomi 2F": slope([r["atm_skew_model"] for r in berg["slices"]]), "Heston": slope([r["atm_skew_model"] for r in hes])}
    figures(fwd_res, rel, stab, sl, rough, berg, hes)
    res = {"forward_variance": fwdvar, "rough_bergomi": rough, "bergomi_2f": berg, "heston_doc16": {"params": h, "slices": hes},
           "atm_skew_power_law_exponents": exps, "forward_smile": fwd, "heston_term_structure_stability": {k: v for k, v in stab.items() if k != "series"}}
    (OUT / "e25_rough_bergomi_lsv.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
