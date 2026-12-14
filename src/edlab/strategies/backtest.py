import math

import numpy as np
from scipy.stats import kurtosis, norm, skew


def performance(returns, periods_per_year=12):
    r = np.asarray(returns, dtype=float)
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    dd = 1.0 - wealth / peak
    sd = r.std(ddof=1)
    return {"periods": int(len(r)), "mean": float(r.mean()), "vol_annual": float(sd * math.sqrt(periods_per_year)),
            "sharpe": float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan"),
            "skew": float(skew(r)), "excess_kurtosis": float(kurtosis(r)), "hit_rate": float((r > 0).mean()),
            "worst": float(r.min()), "best": float(r.max()), "max_drawdown": float(dd.max()),
            "cagr": float(wealth[-1] ** (periods_per_year / len(r)) - 1.0)}


def probabilistic_sharpe(returns, benchmark_sharpe=0.0):
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    denom = math.sqrt(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2)
    return float(norm.cdf((sr - benchmark_sharpe) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials, var_sharpe):
    gamma = 0.5772156649
    return math.sqrt(var_sharpe) * ((1 - gamma) * norm.ppf(1 - 1.0 / n_trials) + gamma * norm.ppf(1 - 1.0 / (n_trials * math.e)))


def deflated_sharpe(returns, n_trials, var_sharpe_across_trials):
    return probabilistic_sharpe(returns, expected_max_sharpe(n_trials, var_sharpe_across_trials))
