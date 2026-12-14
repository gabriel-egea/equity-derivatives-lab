from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParityFit:
    forward: float
    discount: float
    expiry: float
    strikes: np.ndarray
    residuals: np.ndarray
    used: np.ndarray

    @property
    def rate(self):
        return -np.log(self.discount) / self.expiry

    def carry(self, spot):
        return np.log(self.forward / spot) / self.expiry

    def dividend_yield(self, spot, rate=None):
        return (self.rate if rate is None else rate) - self.carry(spot)


def forward_from_pair(strike, call, put, discount):
    return strike + (call - put) / discount


def implied_forward(strikes, call_mid, put_mid, expiry, weights=None, n_sigma=4.0, max_iter=10):
    K = np.asarray(strikes, dtype=float)
    y = np.asarray(call_mid, dtype=float) - np.asarray(put_mid, dtype=float)
    w = np.ones_like(K) if weights is None else np.asarray(weights, dtype=float)
    used = np.isfinite(y) & np.isfinite(K) & (w > 0)
    for _ in range(max_iter):
        X = np.column_stack([np.ones(used.sum()), K[used]])
        sw = np.sqrt(w[used])
        (a, b), *_ = np.linalg.lstsq(X * sw[:, None], y[used] * sw, rcond=None)
        res = y - (a + b * K)
        scale = 1.4826 * np.median(np.abs(res[used] - np.median(res[used])))
        keep = used & (np.abs(res) <= n_sigma * max(scale, 1e-9 * (1.0 + np.abs(y[used]).max())))
        if keep.sum() < 3 or np.array_equal(keep, used):
            break
        used = keep
    discount = -b
    if discount <= 0:
        raise ValueError("fitted discount factor is not positive")
    return ParityFit(forward=a / discount, discount=discount, expiry=float(expiry),
                     strikes=K, residuals=res, used=used)
