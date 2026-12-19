import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
from scipy.stats import norm

from edlab.formulas.black import bsm_price

Phi = norm.cdf


def _d(t, x, r, q, vol, sign):
    t = np.maximum(t, 1e-300)
    return (np.log(x) + (r - q) * t + sign * 0.5 * vol * vol * t) / (vol * np.sqrt(t))


class ALOBoundary:
    def __init__(self, K, T, r, q, vol, n_nodes=24, n_quad=48, iterations=60, tol=1e-10, scheme="B"):
        K, T, r, q, vol = float(K), float(T), float(r), float(q), float(vol)
        self.K, self.T, self.r, self.q, self.vol = K, T, r, q, vol
        k = np.arange(n_nodes)
        z = 0.5 * (1 - np.cos(np.pi * k / (n_nodes - 1)))
        self.tau = T * z ** 2
        b0 = K * min(1.0, r / q) if q > 0 else K
        self.B = np.full(n_nodes, b0)
        y, wq = roots_legendre(n_quad)
        self.y, self.wq = 0.5 * (y + 1), 0.5 * wq
        self.iterations_used = 0
        for it in range(iterations):
            new = self._update(scheme)
            err = np.max(np.abs(new - self.B) / K)
            self.B = new
            self.iterations_used = it + 1
            if err < tol:
                break

    def _interp(self, tau):
        s = np.sqrt(self.tau / self.T)
        cs = CubicSpline(s, np.log(self.B))
        return np.exp(cs(np.sqrt(np.clip(tau, 0.0, self.T) / self.T)))

    def __call__(self, tau):
        return self._interp(np.asarray(tau, dtype=float))

    def _update(self, scheme="B"):
        K, r, q, vol = self.K, self.r, self.q, self.vol
        tau = self.tau[1:, None]
        Bt = self.B[1:, None]
        u = tau * (1 - self.y[None, :] ** 2)
        jac = 2 * tau * self.y[None, :] * self.wq[None, :]
        Bu = self._interp(u)
        x = Bt / Bu
        t = tau - u
        dm_full, dp_full = _d(tau, Bt / K, r, q, vol, -1), _d(tau, Bt / K, r, q, vol, 1)
        dm, dp = _d(t, x, r, q, vol, -1), _d(t, x, r, q, vol, 1)
        er, eq = np.exp(r * u), np.exp(q * u)
        NA = Phi(dm_full) + r * np.sum(jac * er * Phi(dm), axis=1, keepdims=True)
        DA = Phi(dp_full) + q * np.sum(jac * eq * Phi(dp), axis=1, keepdims=True)
        if scheme == "A":
            Nn, Dd = NA, DA
        else:
            st = vol * np.sqrt(np.maximum(t, 1e-300))
            Nn = norm.pdf(dm_full) / (vol * np.sqrt(tau)) + r * np.sum(jac * er * norm.pdf(dm) / st, axis=1, keepdims=True)
            Dd = norm.pdf(dp_full) / (vol * np.sqrt(tau)) + Phi(dp_full) + q * np.sum(jac * eq * (Phi(dp) + norm.pdf(dp) / st), axis=1, keepdims=True)
        new = self.B.copy()
        new[0] = K * min(1.0, r / q) if q > 0 else K
        with np.errstate(divide="ignore", invalid="ignore"):
            cand = (K * np.exp(-(r - q) * tau) * Nn / Dd)[:, 0]
            alt = (K * np.exp(-(r - q) * tau) * NA / DA)[:, 0]
        cand = np.where(np.isfinite(cand) & (cand > 0), cand, alt)
        cap = K * min(1.0, r / q) if q > 0 else K
        new[1:] = np.clip(np.where(np.isfinite(cand), cand, self.B[1:]), 1e-8 * K, cap)
        return new


def alo_put(S, K, T, r, vol, q=0.0, boundary=None, n_quad=64, **kw):
    b = boundary or ALOBoundary(K, T, r, q, vol, **kw)
    euro = float(bsm_price(S, K, T, r, vol, q, "put"))
    y, w = roots_legendre(n_quad)
    y, w = 0.5 * (y + 1), 0.5 * w
    s = T * y ** 2
    ds = 2 * T * y * w
    Bu = b(T - s)
    x = S / Bu
    prem = np.sum(ds * (r * K * np.exp(-r * s) * Phi(-_d(s, x, r, q, vol, -1)) - q * S * np.exp(-q * s) * Phi(-_d(s, x, r, q, vol, 1))))
    if S <= float(b(T)):
        return K - S, b
    return max(euro + float(prem), K - S, euro), b


def alo_call(S, K, T, r, vol, q=0.0, **kw):
    price, b = alo_put(K, S, T, q, vol, r, **kw)
    return price, b
