import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded


def uniform_grid(s_min, s_max, n):
    return np.linspace(s_min, s_max, n + 1)


def sinh_grid(s_min, s_max, center, n, intensity=0.1):
    alpha = intensity * center
    x = np.linspace(math.asinh((s_min - center) / alpha), math.asinh((s_max - center) / alpha), n + 1)
    S = center + alpha * np.sinh(x)
    S[0], S[-1] = s_min, s_max
    return S


def _coefficients(S, a, b, c):
    hm = S[1:-1] - S[:-2]
    hp = S[2:] - S[1:-1]
    lower = (2.0 * a - b * hp) / (hm * (hm + hp))
    upper = (2.0 * a + b * hm) / (hp * (hm + hp))
    diag = -(2.0 * a - b * (hp - hm)) / (hm * hp) - c
    return lower, diag, upper


def _apply(lower, diag, upper, V):
    return lower * V[:-2] + diag * V[1:-1] + upper * V[2:]


def _banded(lower, diag, upper, theta, dt):
    n = len(diag)
    ab = np.zeros((3, n))
    ab[0, 1:] = -theta * dt * upper[:-1]
    ab[1] = 1.0 - theta * dt * diag
    ab[2, :-1] = -theta * dt * lower[1:]
    return ab


def brennan_schwartz(ab, rhs, g):
    a_l, a_d, a_u = ab[2, :-1], ab[1], ab[0, 1:]
    n = len(a_d)
    put_like = g[0] >= g[-1]
    if not put_like:
        a_l, a_u = a_u[::-1], a_l[::-1]
        a_d, rhs, g = a_d[::-1], rhs[::-1], g[::-1]
    d = a_d.copy()
    b = rhs.copy()
    for i in range(n - 2, -1, -1):
        m = a_u[i] / d[i + 1]
        d[i] -= m * a_l[i]
        b[i] -= m * b[i + 1]
    x = np.empty(n)
    x[0] = max(b[0] / d[0], g[0])
    for i in range(1, n):
        x[i] = max((b[i] - a_l[i - 1] * x[i - 1]) / d[i], g[i])
    return x if put_like else x[::-1]


def _solve_step(S, V, dt, theta, coef, bc_new, obstacle=None, method="penalty", omega=1.2, tol=1e-10, state=None):
    lower, diag, upper = coef
    rhs = V[1:-1] + (1.0 - theta) * dt * _apply(lower, diag, upper, V)
    rhs[0] += theta * dt * lower[0] * bc_new[0]
    rhs[-1] += theta * dt * upper[-1] * bc_new[1]
    ab = _banded(lower, diag, upper, theta, dt)
    if obstacle is not None and method == "ikonen_toivanen":
        g = obstacle[1:-1]
        lam = state.get("lambda", np.zeros_like(g)) if state is not None else np.zeros_like(g)
        u_tilde = solve_banded((1, 1), ab, rhs + dt * lam)
        x = np.maximum(u_tilde - dt * lam, g)
        if state is not None:
            state["lambda"] = np.maximum(0.0, lam + (g - u_tilde) / dt)
        out = np.empty_like(V)
        out[1:-1] = x
        out[0], out[-1] = bc_new
        return out
    if obstacle is not None and method == "brennan_schwartz":
        out = np.empty_like(V)
        out[1:-1] = brennan_schwartz(ab, rhs, obstacle[1:-1])
        out[0], out[-1] = bc_new
        return out
    x = solve_banded((1, 1), ab, rhs)
    if obstacle is not None:
        g = obstacle[1:-1]
        if method == "penalty":
            big = 1e8
            for _ in range(50):
                active = (x < g).astype(float)
                ab_p = ab.copy()
                ab_p[1] += big * active
                x_new = solve_banded((1, 1), ab_p, rhs + big * active * g)
                if np.array_equal((x_new < g - 1e-12).astype(float) + 0.0, active) or np.max(np.abs(x_new - x)) < tol:
                    x = x_new
                    break
                x = x_new
            x = np.maximum(x, g)
        elif method == "psor":
            a_l, a_d, a_u = ab[2, :-1], ab[1], ab[0, 1:]
            x = np.maximum(x, g)
            for _ in range(10000):
                err = 0.0
                for i in range(len(x)):
                    s = rhs[i]
                    if i > 0:
                        s -= a_l[i - 1] * x[i - 1]
                    if i < len(x) - 1:
                        s -= a_u[i] * x[i + 1]
                    y = max(g[i], x[i] + omega * (s / a_d[i] - x[i]))
                    err = max(err, abs(y - x[i]))
                    x[i] = y
                if err < tol:
                    break
        else:
            raise ValueError(method)
    out = np.empty_like(V)
    out[1:-1] = x
    out[0], out[-1] = bc_new
    return out


@dataclass
class PDEResult:
    price: float
    delta: float
    gamma: float
    theta: float
    grid: np.ndarray
    values: np.ndarray


def _payoff(S, K, kind):
    if kind == "digital-call":
        return (S > K).astype(float)
    if kind == "digital-put":
        return (S < K).astype(float)
    return np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)


def _greeks_at(S, V, S0):
    spline = CubicSpline(S, V)
    return float(spline(S0)), float(spline(S0, 1)), float(spline(S0, 2))


def black_scholes_pde(S0, K, T, r, vol, q=0.0, kind="call", american=False, n_space=400, n_time=200, scheme="cn",
                      rannacher_steps=4, grid="sinh", s_max_mult=4.0, barrier=None, barrier_type=None, dividends=(),
                      american_method="penalty", vol_fn=None):
    theta = {"explicit": 0.0, "implicit": 1.0, "cn": 0.5}[scheme]
    s_low, s_high = 0.0, s_max_mult * max(S0, K)
    if barrier is not None:
        if barrier_type == "down-and-out":
            s_low = barrier
        elif barrier_type == "up-and-out":
            s_high = barrier
        elif barrier_type == "double-out":
            s_low, s_high = barrier
        else:
            raise ValueError(barrier_type)
    S = sinh_grid(s_low, s_high, K, n_space) if grid == "sinh" else uniform_grid(s_low, s_high, n_space)
    payoff = _payoff(S, K, kind)
    V = payoff.copy()
    if barrier is not None:
        if barrier_type in ("down-and-out", "double-out"):
            V[0] = 0.0
        if barrier_type in ("up-and-out", "double-out"):
            V[-1] = 0.0
    dt = T / n_time
    divs = sorted(((T - t, D) for t, D in dividends if 0 < t < T), key=lambda x: x[0])

    def boundary(tau):
        if kind.startswith("digital"):
            lo_val = math.exp(-r * tau) if kind == "digital-put" else 0.0
            hi_val = math.exp(-r * tau) if kind == "digital-call" else 0.0
        else:
            lo_val = 0.0 if kind == "call" else (K if american else K * math.exp(-r * tau)) - S[0] * math.exp(-q * tau)
            hi_val = S[-1] * math.exp(-q * tau) - K * math.exp(-r * tau) if kind == "call" else 0.0
        if american and kind == "call":
            hi_val = max(hi_val, S[-1] - K)
        if american and kind == "put":
            lo_val = max(lo_val, K - S[0])
        if barrier is not None:
            if barrier_type in ("down-and-out", "double-out"):
                lo_val = 0.0
            if barrier_type in ("up-and-out", "double-out"):
                hi_val = 0.0
        return lo_val, hi_val

    obstacle = payoff if american else None
    it_state = {}
    applied = set()
    prev = V
    tau = 0.0
    step = 0
    while step < n_time:
        sub = 2 if step < rannacher_steps // 2 and scheme == "cn" and rannacher_steps > 0 else 1
        h = dt / sub
        for _ in range(sub):
            t_mid = T - (tau + h)
            sig = vol if vol_fn is None else vol_fn(S[1:-1], t_mid)
            coef = _coefficients(S, 0.5 * sig ** 2 * S[1:-1] ** 2, (r - q) * S[1:-1], r)
            th = 1.0 if sub == 2 else theta
            prev = V
            V = _solve_step(S, V, h, th, coef, boundary(tau + h), obstacle, american_method, state=it_state)
            tau += h
        step += 1
        for idx_div, (td, D) in enumerate(divs):
            if idx_div not in applied and td <= tau + 1e-12:
                applied.add(idx_div)
                shifted = np.interp(np.maximum(S - D, S[0]), S, V)
                V = np.maximum(shifted, payoff) if american else shifted
    price, delta, gamma = _greeks_at(S, V, S0)
    theta_val = -(price - _greeks_at(S, prev, S0)[0]) / h
    return PDEResult(price, delta, gamma, theta_val, S, V)


def dupire_forward_pde(S0, T, r, q, local_vol, k_max_mult=4.0, n_space=400, n_time=200, rannacher_steps=4):
    K = sinh_grid(0.0, k_max_mult * S0, S0, n_space)
    C = np.maximum(S0 - K, 0.0)
    dt = T / n_time
    t = 0.0
    for step in range(n_time):
        sub = 2 if step < rannacher_steps // 2 else 1
        h = dt / sub
        for _ in range(sub):
            sig = local_vol(K[1:-1], t + 0.5 * h)
            coef = _coefficients(K, 0.5 * sig ** 2 * K[1:-1] ** 2, -(r - q) * K[1:-1], q)
            C = _solve_step(K, C, h, 1.0 if sub == 2 else 0.5, coef, (S0 * math.exp(-q * (t + h)), 0.0))
            t += h
    return K, C
