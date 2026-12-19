import math

import numpy as np
from scipy.stats import chi2, ks_2samp, spearmanr


def kupiec_pof(exceptions, n, alpha):
    x = int(exceptions)
    p = 1 - alpha
    phat = x / n
    def ll(q):
        a = (n - x) * math.log(1 - q) if q < 1 else (0.0 if x == n else -math.inf)
        b = x * math.log(q) if q > 0 else (0.0 if x == 0 else -math.inf)
        return a + b
    lr = -2 * (ll(p) - ll(phat))
    return {"exceptions": x, "expected": n * p, "lr": lr, "p_value": float(1 - chi2.cdf(lr, 1))}


def christoffersen(hits):
    h = np.asarray(hits, int)
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def term(n, q):
        return n * math.log(q) if n > 0 and q > 0 else 0.0
    l_null = term(n00 + n10, 1 - pi) + term(n01 + n11, pi)
    l_alt = term(n00, 1 - pi0) + term(n01, pi0) + term(n10, 1 - pi1) + term(n11, pi1)
    lr = -2 * (l_null - l_alt)
    return {"lr_independence": lr, "p_value": float(1 - chi2.cdf(lr, 1)), "p_exception_after_exception": pi1, "p_exception_after_quiet": pi0,
            "transitions": [n00, n01, n10, n11]}


def conditional_coverage(hits, alpha):
    h = np.asarray(hits, int)
    k = kupiec_pof(h.sum(), len(h), alpha)
    c = christoffersen(h)
    lr = k["lr"] + c["lr_independence"]
    return {"lr": lr, "p_value": float(1 - chi2.cdf(lr, 2)), "kupiec": k, "independence": c}


def basel_traffic_light(exceptions_250):
    x = int(exceptions_250)
    if x <= 4:
        return "green", 0.0
    if x <= 9:
        return "yellow", {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}[x]
    return "red", 1.0


def rolling_hs_var(pnl, window=250, alpha=0.99):
    p = np.asarray(pnl, float)
    out = np.full(len(p), np.nan)
    for t in range(window, len(p)):
        out[t] = -np.quantile(p[t - window:t], 1 - alpha)
    return out


def pla_test(hpl, rtpl):
    hpl, rtpl = np.asarray(hpl, float), np.asarray(rtpl, float)
    rho = float(spearmanr(hpl, rtpl).statistic)
    ks = float(ks_2samp(hpl, rtpl).statistic)
    if rho >= 0.80 and ks <= 0.09:
        zone = "green"
    elif rho < 0.70 or ks > 0.12:
        zone = "red"
    else:
        zone = "amber"
    return {"spearman": rho, "ks": ks, "zone": zone}
