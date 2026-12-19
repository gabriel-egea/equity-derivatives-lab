import math

import numpy as np
from scipy.interpolate import interp1d

from edlab.formulas._common import option_sign


def _crr(T, r, vol, N):
    dt = T / N
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    p = (math.exp(r * dt) - d) / (u - d)
    return dt, u, d, p


def dividend_tree_nonrecombining(S, K, T, r, vol, td, D, kind="call", american=False, N=200):
    w = option_sign(kind)
    dt, u, d, p = _crr(T, r, vol, N)
    disc = math.exp(-r * dt)
    m = int(round(td / dt))
    m = min(max(m, 1), N - 1)
    n_after = N - m
    j = np.arange(m + 1)
    s_m = S * u ** j * d ** (m - j)
    s_ex = np.maximum(s_m - D, 1e-12)
    values_m = np.empty(m + 1)
    for i, s0 in enumerate(s_ex):
        jj = np.arange(n_after + 1)
        st = s0 * u ** jj * d ** (n_after - jj)
        v = np.maximum(w * (st - K), 0.0)
        for k in range(n_after - 1, -1, -1):
            jj = np.arange(k + 1)
            v = disc * (p * v[1:] + (1 - p) * v[:-1])
            if american:
                v = np.maximum(v, w * (s0 * u ** jj * d ** (k - jj) - K))
        values_m[i] = v[0]
    if american:
        values_m = np.maximum(values_m, w * (s_m - K))
    v = values_m
    for k in range(m - 1, -1, -1):
        jj = np.arange(k + 1)
        v = disc * (p * v[1:] + (1 - p) * v[:-1])
        if american:
            v = np.maximum(v, w * (S * u ** jj * d ** (k - jj) - K))
    return float(v[0])


def dividend_tree_interpolated(S, K, T, r, vol, td, D, kind="call", american=False, N=500):
    w = option_sign(kind)
    dt, u, d, p = _crr(T, r, vol, N)
    disc = math.exp(-r * dt)
    m = min(max(int(round(td / dt)), 1), N - 1)
    jj = np.arange(N + 1)
    spots = S * u ** jj * d ** (N - jj)
    v = np.maximum(w * (spots - K), 0.0)
    for k in range(N - 1, -1, -1):
        jj = np.arange(k + 1)
        spots = S * u ** jj * d ** (k - jj)
        v = disc * (p * v[1:] + (1 - p) * v[:-1])
        if k == m:
            f = interp1d(np.log(spots), v, kind="cubic", fill_value="extrapolate")
            shifted = np.maximum(spots - D, spots[0] * 1e-6)
            v_after = f(np.log(shifted))
            low = shifted < spots[0]
            v_after = np.where(low, np.interp(shifted, spots, v), v_after)
            v = v_after
        if american:
            v = np.maximum(v, w * (spots - K))
    return float(v[0])


def implied_trinomial(S, r, q, T, N, call_price, put_price, dx=None, vol_guess=0.2):
    dt = T / N
    dx = dx or vol_guess * math.sqrt(3 * dt)
    levels, probs = [np.array([S])], []
    Q = np.array([1.0])
    lam = []
    for n in range(N):
        s_now = S * np.exp(dx * np.arange(-n, n + 1))
        s_next = S * np.exp(dx * np.arange(-(n + 1), n + 2))
        F = s_now * math.exp((r - q) * dt)
        t_next = (n + 1) * dt
        m = len(s_now)
        pu = np.zeros(m)
        pd = np.zeros(m)
        center = n
        for i in range(m - 1, center - 1, -1):
            K = s_next[i + 1]
            C = call_price(K, t_next) * math.exp(r * dt)
            num = C - sum(Q[k] * (F[k] - K) for k in range(i + 1, m))
            pu[i] = num / (Q[i] * (s_next[i + 2] - K))
            pd[i] = (F[i] - s_next[i + 1] - pu[i] * (s_next[i + 2] - s_next[i + 1])) / (s_next[i] - s_next[i + 1])
        for i in range(0, center):
            K = s_next[i + 1]
            Pv = put_price(K, t_next) * math.exp(r * dt)
            num = Pv - sum(Q[k] * (K - F[k]) for k in range(0, i))
            pd[i] = num / (Q[i] * (K - s_next[i]))
            pu[i] = (F[i] - s_next[i + 1] - pd[i] * (s_next[i] - s_next[i + 1])) / (s_next[i + 2] - s_next[i + 1])
        bad = (pu < 0) | (pd < 0) | (pu + pd > 1)
        if bad.any():
            for i in np.where(bad)[0]:
                pm = 1.0 / 3.0
                a = s_next[i + 2] - s_next[i + 1]
                b = s_next[i] - s_next[i + 1]
                rhs = F[i] - s_next[i + 1]
                tot = 1 - pm
                pu[i] = (rhs - tot * b) / (a - b)
                pd[i] = tot - pu[i]
                if pu[i] < 0 or pd[i] < 0:
                    pu[i] = max(min(pu[i], tot), 0.0)
                    pd[i] = tot - pu[i]
        Qn = np.zeros(m + 2)
        disc = math.exp(-r * dt)
        pm_ = 1 - pu - pd
        Qn[2:] += Q * pu * disc
        Qn[1:-1] += Q * pm_ * disc
        Qn[:-2] += Q * pd * disc
        probs.append((pu.copy(), pd.copy(), int(np.sum(bad & (Q > 1e-6))), bad.copy()))
        lam.append(Q)
        Q = Qn
        levels.append(s_next)
    return {"levels": levels, "probs": probs, "arrow_debreu": lam + [Q], "dt": dt, "dx": dx}


def implied_tree_local_vol(tree):
    out = []
    dt = tree["dt"]
    for n, (pu, pd, *_rest) in enumerate(tree["probs"]):
        s_now = tree["levels"][n]
        s_next = tree["levels"][n + 1]
        F = pu * s_next[2:] + (1 - pu - pd) * s_next[1:-1] + pd * s_next[:-2]
        var = pu * (s_next[2:] - F) ** 2 + (1 - pu - pd) * (s_next[1:-1] - F) ** 2 + pd * (s_next[:-2] - F) ** 2
        out.append((s_now, np.sqrt(var / (F ** 2 * dt))))
    return out


def tree_price(tree, payoff, r, american=False, exercise=None):
    disc = math.exp(-r * tree["dt"])
    levels = tree["levels"]
    v = payoff(levels[-1])
    for n in range(len(levels) - 2, -1, -1):
        pu, pd = tree["probs"][n][:2]
        v = disc * (pu * v[2:] + (1 - pu - pd) * v[1:-1] + pd * v[:-2])
        if american and exercise is not None:
            v = np.maximum(v, exercise(levels[n]))
    return float(v[0])


def trinomial_amm(S, K, T, r, vol, q=0.0, kind="put", american=True, N=50, band=6):
    w = option_sign(kind)
    dt = T / N
    h = vol * math.sqrt(3 * dt)
    nu = r - q - 0.5 * vol ** 2

    def probs(h_, dt_):
        a = vol ** 2 * dt_ / h_ ** 2
        b = nu * dt_ / h_
        return 0.5 * (a + b * b + b), 0.5 * (a + b * b - b), 1 - a - b * b

    pu, pd, pm = probs(h, dt)
    disc = math.exp(-r * dt)
    x0 = math.log(S)
    j_last = np.arange(-N, N + 1)
    xk = math.log(K)
    xs_final = x0 + j_last * h
    hf, dtf = h / 2, dt / 4
    pu_f, pd_f, pm_f = probs(hf, dtf)
    disc_f = math.exp(-r * dtf)
    jc = int(round((xk - x0) / h))
    x_coarse_prev = x0 + np.arange(-(N - 1), N) * h
    v_prev = np.empty(len(x_coarse_prev))
    pay = lambda x: np.maximum(w * (np.exp(x) - K), 0.0)
    v_final = pay(xs_final)
    v_prev = disc * (pu * v_final[2:] + pm * v_final[1:-1] + pd * v_final[:-2])
    if american:
        v_prev = np.maximum(v_prev, pay(x_coarse_prev))
    jj = np.arange(-(N - 1), N)
    near = np.abs(jj - jc) <= band
    if near.any():
        lo = x0 + (jj[near].min() - 1) * h
        hi = x0 + (jj[near].max() + 1) * h
        nf = int(round((hi - lo) / hf))
        grid0 = lo - 4 * hf + hf * np.arange(nf + 9)
        v = pay(grid0)
        g = grid0
        for _ in range(4):
            v = disc_f * (pu_f * v[2:] + pm_f * v[1:-1] + pd_f * v[:-2])
            g = g[1:-1]
            if american:
                v = np.maximum(v, pay(g))
        v_prev[near] = np.interp(x_coarse_prev[near], g, v)
    v = v_prev
    for k in range(N - 2, -1, -1):
        v = disc * (pu * v[2:] + pm * v[1:-1] + pd * v[:-2])
        if american:
            v = np.maximum(v, pay(x0 + np.arange(-k, k + 1) * h))
    return float(v[0])


def trinomial_plain(S, K, T, r, vol, q=0.0, kind="put", american=True, N=50):
    return trinomial_amm(S, K, T, r, vol, q, kind, american, N, band=-1)
