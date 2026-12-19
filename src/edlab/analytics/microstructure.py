import math

import numpy as np


def parzen(x):
    x = np.abs(np.asarray(x, float))
    return np.where(x <= 0.5, 1 - 6 * x ** 2 + 6 * x ** 3, np.where(x <= 1.0, 2 * (1 - x) ** 3, 0.0))


def autocovariance(r, h):
    r = np.asarray(r, float)
    if h == 0:
        return float(r @ r)
    return float(r[h:] @ r[:-h])


def realized_kernel(r, H=None, sparse_rv=None):
    r = np.asarray(r, float)
    n = len(r)
    if H is None:
        omega2 = noise_variance(r)
        iv = subsampled_rv(np.concatenate([[0.0], np.cumsum(r)]), max(1, n // 78)) if sparse_rv is None else sparse_rv
        xi2 = omega2 / max(iv, 1e-300)
        H = int(math.ceil(3.5134 * xi2 ** 0.4 * n ** 0.6))
    out = autocovariance(r, 0)
    for h in range(1, H + 1):
        out += 2 * parzen(h / (H + 1)) * autocovariance(r, h)
    return float(out), H


def noise_variance(r):
    r = np.asarray(r, float)
    return float(max(-autocovariance(r, 1) / (len(r) - 1), 1e-300))


def subsampled_rv(log_prices, k):
    p = np.asarray(log_prices, float)
    vals = [np.sum(np.diff(p[o::k]) ** 2) for o in range(k)]
    return float(np.mean(vals))


def two_scale_rv(log_prices, k):
    p = np.asarray(log_prices, float)
    n = len(p) - 1
    rv_all = float(np.sum(np.diff(p) ** 2))
    rv_avg = subsampled_rv(p, k)
    nbar = (n - k + 1) / k
    return (rv_avg - nbar / n * rv_all) / (1 - nbar / n)


def signature_plot(log_prices, steps):
    p = np.asarray(log_prices, float)
    return np.array([subsampled_rv(p, k) for k in steps])
