import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from edlab.hedging.dynamic import gamma_scalp
from edlab.intuition.games import expected_max_normal, market_making_game, winners_curse
from edlab.intuition.kelly import kelly_binary, kelly_continuous, kelly_empirical, path_stats, simulate_wealth

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
RAW = ROOT / "data" / "raw"


def load():
    spx = np.genfromtxt(RAW / "spx_daily_ohlc.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vix = np.genfromtxt(RAW / "vix_daily.csv", delimiter=",", names=True, dtype=None, encoding=None)
    vmap = dict(zip(vix["date"], vix["close"]))
    keep = np.array([d in vmap for d in spx["date"]])
    spx = spx[keep]
    return spx["date"], spx["close"], np.array([vmap[d] for d in spx["date"]]) / 100.0


def coin():
    out, pr = np.array([1.0, -1.0]), np.array([0.55, 0.45])
    f_star = kelly_binary(0.55, 1.0)
    rows = []
    for mult in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        w, dd, mn = simulate_wealth(mult * f_star, out, pr, 1000, 5000, seed=3)
        rows.append({"fraction_of_kelly": mult, "bet_size": mult * f_star, "median_wealth": float(np.median(w)),
                     "mean_wealth": float(w.mean()), "prob_ending_below_start": float((w < 1).mean()),
                     "prob_falling_below_half_of_start": float((mn < 0.5).mean()), "median_max_drawdown": float(np.median(dd))})
    return f_star, rows


def monthly_series(dates, closes, vix):
    spx_r, straddle_r, starts = [], [], []
    for start in range(0, len(closes) - 21, 21):
        c = closes[start:start + 22]
        spx_r.append(c[-1] / c[0] - 1.0)
        out = gamma_scalp(c, c[0], 21 / 252, vix[start])
        straddle_r.append(-out["pnl"] / c[0])
        starts.append(int(dates[start]))
    return np.array(starts), np.array(spx_r), np.array(straddle_r)


def sizing(starts, spx_r, straddle_r):
    res = {}
    for name, r in (("sp500_monthly", spx_r), ("short_straddle_delta_hedged_per_unit_notional", straddle_r)):
        f_emp = kelly_empirical(r)
        f_cont = kelly_continuous(r.mean(), r.std())
        worst = int(np.argmin(r))
        stats = {}
        for mult in (0.25, 0.5, 1.0):
            stats[f"{mult}_kelly"] = path_stats(r, mult * f_emp)
        cagr = {k: v["terminal_wealth"] ** (12 / len(r)) - 1 for k, v in stats.items()}
        res[name] = {"months": len(r), "mean_monthly": float(r.mean()), "std_monthly": float(r.std()),
                     "worst_month": {"start": int(starts[worst]), "return": float(r[worst])},
                     "kelly_empirical_leverage": f_emp, "kelly_mean_variance_leverage": f_cont,
                     "max_leverage_before_ruin": float(1.0 / -r.min()),
                     "in_sample_paths": stats, "annual_growth": cagr}
    hist = straddle_r[:len(straddle_r) // 2]
    f_train = kelly_empirical(hist)
    later = straddle_r[len(straddle_r) // 2:]
    res["short_straddle_out_of_sample"] = {"kelly_from_first_half": f_train, "first_half_end": int(starts[len(straddle_r) // 2]),
                                           "second_half_full_kelly": path_stats(later, f_train),
                                           "second_half_half_kelly": path_stats(later, 0.5 * f_train)}
    return res


def mm_game():
    out = {}
    for hw in (1.0, 3.0, 8.0, 15.0):
        runs = [market_making_game(130.0, 100.0, 20.0, 10.0, hw, 40, seed=s) for s in range(200)]
        err = np.array([np.abs(r[:, 1] - 130.0) for r in runs])
        pnl = np.array([r[-1, 4] for r in runs])
        fills = np.array([np.mean(r[:, 2] != 0) for r in runs])
        out[f"half_width_{hw:g}"] = {"error_after_5": float(err[:, 5].mean()), "error_after_20": float(err[:, 20].mean()),
                                     "error_after_40": float(err[:, -1].mean()), "fill_rate": float(fills.mean()),
                                     "pnl_after_40": float(pnl.mean())}
    return out


def curse():
    rows = []
    for n in (2, 5, 10, 30):
        naive = winners_curse(n, 5.0, seed=n)
        rows.append({"bidders": n, "naive_winner_profit": naive["mean_winner_profit"],
                     "shade_needed": 5.0 * expected_max_normal(n)})
    return rows


def main():
    dates, closes, vix = load()
    f_star, coin_rows = coin()
    starts, spx_r, straddle_r = monthly_series(dates, closes, vix)
    summary = {"coin_p055": {"kelly_fraction": f_star, "rows": coin_rows}, "real_sizing": sizing(starts, spx_r, straddle_r),
               "market_making_game_true_130_prior_100_20_signal_noise_10": mm_game(), "winners_curse_signal_noise_5": curse()}
    OUT.mkdir(exist_ok=True)
    (OUT / "e11_trading_intuition.json").write_text(json.dumps(summary, indent=2, default=float))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    f_emp = summary["real_sizing"]["short_straddle_delta_hedged_per_unit_notional"]["kelly_empirical_leverage"]
    yrs = 2004 + np.arange(len(straddle_r)) / 12
    for mult in (0.25, 0.5, 1.0):
        w = np.cumprod(np.maximum(1 + mult * f_emp * straddle_r, 1e-9))
        ax[0].semilogy(yrs, w, label=f"{mult:g} x Kelly ({mult * f_emp:.1f}x notional)")
    ax[0].set_title("Selling 1-month SPX straddles, delta hedged, Kelly sizing")
    ax[0].set_ylabel("wealth (log scale)")
    ax[0].legend(fontsize=8)
    mults = [r["fraction_of_kelly"] for r in coin_rows]
    ax[1].plot(mults, [r["median_wealth"] for r in coin_rows], "o-", label="median wealth after 1000 bets")
    ax[1].set_yscale("log")
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set_xlabel("bet size as a multiple of Kelly")
    ax[1].set_title("55% coin, even odds")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "e11_trading_intuition.png", dpi=130)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
