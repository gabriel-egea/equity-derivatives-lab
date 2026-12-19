import numpy as np


def implied_correlation(index_vol, weights, vols):
    w = np.asarray(weights, float)
    s = np.asarray(vols, float)
    ws = w * s
    num = index_vol ** 2 - np.sum(ws ** 2)
    den = np.sum(ws) ** 2 - np.sum(ws ** 2)
    return float(num / den)


def average_pairwise_correlation(returns, weights=None):
    R = np.asarray(returns, float)
    C = np.corrcoef(R.T)
    n = C.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    W = np.outer(w, w)
    mask = ~np.eye(n, dtype=bool)
    return float(np.sum(W[mask] * C[mask]) / np.sum(W[mask]))


def rolling_correlation_measures(index_returns, stock_returns, weights, window):
    I = np.asarray(index_returns, float)
    R = np.asarray(stock_returns, float)
    w = np.asarray(weights, float) / np.sum(weights)
    basket = R @ w
    out = {"pairwise": [], "basket_implied_formula": [], "index_formula": [], "dispersion": []}
    for t in range(window, len(I) + 1):
        Rw = R[t - window:t]
        vols = Rw.std(axis=0, ddof=1) * np.sqrt(252)
        vb = basket[t - window:t].std(ddof=1) * np.sqrt(252)
        vi = I[t - window:t].std(ddof=1) * np.sqrt(252)
        out["pairwise"].append(average_pairwise_correlation(Rw, w * vols))
        out["basket_implied_formula"].append(implied_correlation(vb, w, vols))
        out["index_formula"].append(implied_correlation(vi, w, vols))
        out["dispersion"].append(float(np.sqrt(max(np.sum(w * vols ** 2) - vb ** 2, 0.0))))
    return {k: np.array(v) for k, v in out.items()}


def correlation_swap_pnl(implied, realized, notional=1.0):
    return notional * (np.asarray(realized, float) - np.asarray(implied, float))
