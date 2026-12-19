import math

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RectBivariateSpline
from scipy.sparse.linalg import splu


def _grid_s(K, s_max, m, c):
    xi = np.linspace(math.asinh(-K / c), math.asinh((s_max - K) / c), m + 1)
    s = K + c * np.sinh(xi)
    s[0], s[-1] = 0.0, s_max
    return s


def _grid_v(v_max, m, d):
    eta = np.linspace(0.0, math.asinh(v_max / d), m + 1)
    v = d * np.sinh(eta)
    v[-1] = v_max
    return v


def _first(x):
    n = len(x)
    h = np.diff(x)
    rows, cols, vals = [], [], []
    for i in range(1, n - 1):
        hm, hp = h[i - 1], h[i]
        rows += [i, i, i]
        cols += [i - 1, i, i + 1]
        vals += [-hp / (hm * (hm + hp)), (hp - hm) / (hm * hp), hm / (hp * (hm + hp))]
    h0, h1 = h[0], h[1]
    rows += [0, 0, 0]
    cols += [0, 1, 2]
    vals += [-(2 * h0 + h1) / (h0 * (h0 + h1)), (h0 + h1) / (h0 * h1), -h0 / (h1 * (h0 + h1))]
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def _second(x):
    n = len(x)
    h = np.diff(x)
    rows, cols, vals = [], [], []
    for i in range(1, n - 1):
        hm, hp = h[i - 1], h[i]
        rows += [i, i, i]
        cols += [i - 1, i, i + 1]
        vals += [2 / (hm * (hm + hp)), -2 / (hm * hp), 2 / (hp * (hm + hp))]
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


class HestonADI:
    def __init__(self, K, T, r, q, kappa, theta, xi, rho, m1=100, m2=50, s_max_mult=8.0, v_max=5.0):
        self.K, self.T, self.r, self.q = K, T, r, q
        self.kappa, self.theta, self.xi, self.rho = kappa, theta, xi, rho
        self.s = _grid_s(K, s_max_mult * K, m1, K / 5)
        self.v = _grid_v(v_max, m2, v_max / 500)
        S, V = np.meshgrid(self.s, self.v, indexing="ij")
        self.S, self.V = S.ravel(), V.ravel()
        n1, n2 = len(self.s), len(self.v)
        I1, I2 = sp.identity(n1), sp.identity(n2)
        D1s, D2s = _first(self.s), _second(self.s)
        D1v, D2v = _first(self.v), _second(self.v)
        Sd, Vd = sp.diags(self.S), sp.diags(self.V)
        A1 = 0.5 * Vd @ sp.diags(self.S ** 2) @ sp.kron(D2s, I2) + (r - q) * Sd @ sp.kron(D1s, I2) - 0.5 * r * sp.identity(n1 * n2)
        A2 = 0.5 * xi ** 2 * Vd @ sp.kron(I1, D2v) + kappa * sp.diags(theta - self.V) @ sp.kron(I1, D1v) - 0.5 * r * sp.identity(n1 * n2)
        A0 = rho * xi * Sd @ Vd @ sp.kron(D1s, D1v)
        fixed = np.zeros((n1, n2), bool)
        fixed[0, :] = True
        fixed[-1, :] = True
        fixed[:, -1] = True
        self.fixed = fixed.ravel()
        keep = sp.diags((~self.fixed).astype(float))
        self.A0, self.A1, self.A2 = [(keep @ A).tocsr() for A in (A0, A1, A2)]
        self.A = (self.A0 + self.A1 + self.A2).tocsr()
        self.shape = (n1, n2)

    def boundary(self, tau):
        return np.where(self.S >= self.s[-1] - 1e-12, self.S * math.exp(-self.q * tau) - self.K * math.exp(-self.r * tau),
                        np.where(self.S <= 1e-12, 0.0, self.S * math.exp(-self.q * tau)))

    def _set(self, U, tau):
        U = U.copy()
        U[self.fixed] = self.boundary(tau)[self.fixed]
        return U

    def solve(self, n_steps=50, scheme="hv", theta=None, damping_steps=2):
        theta = {"douglas": 0.5, "cs": 0.5, "mcs": 1 / 3, "hv": 0.5 + math.sqrt(3) / 6}[scheme] if theta is None else theta
        U = np.maximum(self.S - self.K, 0.0)
        U = self._set(U, 0.0)
        I = sp.identity(len(U), format="csc")
        dt = self.T / n_steps
        steps = [(dt / 2, True)] * (2 * damping_steps) + [(dt, False)] * (n_steps - damping_steps)
        cache = {}

        def solver(j, h, th):
            key = (j, h, th)
            if key not in cache:
                A = self.A1 if j == 1 else self.A2
                cache[key] = splu((I - th * h * A).tocsc())
            return cache[key]

        tau = 0.0
        for h, damp in steps:
            tn = tau + h
            if damp:
                Y = U.copy()
                for j in (1, 2):
                    Y = solver(j, h, 1.0).solve(self._set(Y + h * (self.A0 @ U if j == 1 else 0.0), tn))
                U = self._set(Y, tn)
                tau = tn
                continue
            AU = self.A @ U
            Y0 = self._set(U + h * AU, tn)
            Y = Y0
            for j in (1, 2):
                Aj = self.A1 if j == 1 else self.A2
                Y = solver(j, h, theta).solve(self._set(Y - theta * h * (Aj @ U), tn))
            if scheme == "douglas":
                U = Y
            else:
                if scheme == "cs":
                    Yt = Y0 + 0.5 * h * (self.A0 @ Y - self.A0 @ U)
                    base = U
                elif scheme == "mcs":
                    Yt = Y0 + theta * h * (self.A0 @ Y - self.A0 @ U)
                    Yt = Yt + (0.5 - theta) * h * (self.A @ Y - AU)
                    base = U
                else:
                    Yt = Y0 + 0.5 * h * (self.A @ Y - AU)
                    base = Y
                Yt = self._set(Yt, tn)
                for j in (1, 2):
                    Aj = self.A1 if j == 1 else self.A2
                    Yt = solver(j, h, theta).solve(self._set(Yt - theta * h * (Aj @ base), tn))
                U = Yt
            tau = tn
        self.U = U.reshape(self.shape)
        return self.U

    def price(self, S0, v0):
        spline = RectBivariateSpline(self.s, self.v, self.U, kx=3, ky=3)
        return float(spline(S0, v0)[0, 0])

    def greeks(self, S0, v0):
        spline = RectBivariateSpline(self.s, self.v, self.U, kx=3, ky=3)
        return {"price": float(spline(S0, v0)[0, 0]), "delta": float(spline(S0, v0, dx=1)[0, 0]),
                "gamma": float(spline(S0, v0, dx=2)[0, 0]), "dv": float(spline(S0, v0, dy=1)[0, 0])}
