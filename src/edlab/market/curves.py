import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass
class DiscountCurve:
    times: np.ndarray
    discounts: np.ndarray

    def __post_init__(self):
        self.times = np.concatenate([[0.0], np.asarray(self.times, dtype=float)])
        self.discounts = np.concatenate([[1.0], np.asarray(self.discounts, dtype=float)])

    def df(self, t):
        t = np.asarray(t, dtype=float)
        lt = np.log(self.discounts)
        slope = lt[-1] / self.times[-1]
        inside = np.interp(t, self.times, lt)
        return np.exp(np.where(t > self.times[-1], slope * t, inside))

    def zero_rate(self, t):
        t = np.asarray(t, dtype=float)
        return -np.log(self.df(t)) / t

    def forward_rate(self, t1, t2):
        return math.log(float(self.df(t1)) / float(self.df(t2))) / (t2 - t1)


def bootstrap_ois(deposits, swaps):
    times, dfs = [], []
    for T, rate in sorted(deposits):
        times.append(T)
        dfs.append(1.0 / (1.0 + rate * T))
    for T, rate in sorted(swaps):
        pay = np.arange(1, int(round(T)) + 1, dtype=float)

        def resid(d_T):
            curve = DiscountCurve(np.array(times + [T]), np.array(dfs + [d_T]))
            annuity = float(np.sum(curve.df(pay)))
            return rate * annuity - (1.0 - d_T)

        d = brentq(resid, 1e-6, 1.5)
        times.append(T)
        dfs.append(d)
    return DiscountCurve(np.array(times), np.array(dfs))


def par_swap_rate(curve, T):
    pay = np.arange(1, int(round(T)) + 1, dtype=float)
    return (1.0 - float(curve.df(T))) / float(np.sum(curve.df(pay)))
