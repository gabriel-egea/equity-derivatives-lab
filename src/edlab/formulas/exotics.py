import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, ncx2, norm

from edlab.formulas.black import black_price, bsm_price

N = norm.cdf


def _d1(S, K, T, b, vol):
    return (math.log(S / K) + (b + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))


def cash_or_nothing(S, K, T, r, vol, q=0.0, kind="call", cash=1.0):
    d2 = _d1(S, K, T, r - q, vol) - vol * math.sqrt(T)
    return cash * math.exp(-r * T) * (N(d2) if kind == "call" else N(-d2))


def asset_or_nothing(S, K, T, r, vol, q=0.0, kind="call"):
    d1 = _d1(S, K, T, r - q, vol)
    return S * math.exp(-q * T) * (N(d1) if kind == "call" else N(-d1))


def gap_option(S, K_trigger, K_pay, T, r, vol, q=0.0, kind="call"):
    d1 = _d1(S, K_trigger, T, r - q, vol)
    d2 = d1 - vol * math.sqrt(T)
    if kind == "call":
        return S * math.exp(-q * T) * N(d1) - K_pay * math.exp(-r * T) * N(d2)
    return K_pay * math.exp(-r * T) * N(-d2) - S * math.exp(-q * T) * N(-d1)


def power_option(S, K, T, r, vol, power, q=0.0, kind="call"):
    fp = S ** power * math.exp(power * (r - q - 0.5 * vol ** 2) * T + 0.5 * power ** 2 * vol ** 2 * T)
    return float(black_price(fp, K, T, abs(power) * vol, math.exp(-r * T), kind))


def margrabe(S1, S2, T, vol1, vol2, rho, q1=0.0, q2=0.0):
    vol = math.sqrt(vol1 ** 2 + vol2 ** 2 - 2 * rho * vol1 * vol2)
    f1, f2 = S1 * math.exp(-q1 * T), S2 * math.exp(-q2 * T)
    d1 = (math.log(f1 / f2) + 0.5 * vol ** 2 * T) / (vol * math.sqrt(T))
    return f1 * N(d1) - f2 * N(d1 - vol * math.sqrt(T))


def kirk_spread(F1, F2, K, T, vol1, vol2, rho, df=1.0):
    w = F2 / (F2 + K)
    vol = math.sqrt(vol1 ** 2 - 2 * rho * vol1 * vol2 * w + (vol2 * w) ** 2)
    return (F2 + K) * float(black_price(F1 / (F2 + K), 1.0, T, vol, df))


def quanto(S, K, T, r_dom, r_for, vol_s, vol_fx, rho, q=0.0, kind="call", fixed_fx=1.0):
    fwd = S * math.exp((r_for - q - rho * vol_s * vol_fx) * T)
    return fixed_fx * float(black_price(fwd, K, T, vol_s, math.exp(-r_dom * T), kind))


def chooser(S, K, T, t_choose, r, vol, q=0.0):
    call = float(bsm_price(S, K, T, r, vol, q))
    put = float(bsm_price(S, K * math.exp(-(r - q) * (T - t_choose)), t_choose, r, vol, q, "put"))
    return call + math.exp(-q * (T - t_choose)) * put


def _bvn(a, b, rho):
    return float(multivariate_normal.cdf([a, b], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]))


def compound(S, K_outer, K_inner, T1, T2, r, vol, q=0.0, kind="call-on-call"):
    tau = T2 - T1
    s_star = brentq(lambda x: float(bsm_price(x, K_inner, tau, r, vol, q)) - K_outer, 1e-8 * K_inner, 1e3 * (K_inner + K_outer))
    b = r - q
    rho = math.sqrt(T1 / T2)
    a1 = _d1(S, s_star, T1, b, vol)
    a2 = a1 - vol * math.sqrt(T1)
    b1 = _d1(S, K_inner, T2, b, vol)
    b2 = b1 - vol * math.sqrt(T2)
    coc = (S * math.exp(-q * T2) * _bvn(a1, b1, rho) - K_inner * math.exp(-r * T2) * _bvn(a2, b2, rho)
           - K_outer * math.exp(-r * T1) * N(a2))
    if kind == "call-on-call":
        return coc
    if kind == "put-on-call":
        return coc - float(bsm_price(S, K_inner, T2, r, vol, q)) + K_outer * math.exp(-r * T1)
    raise ValueError(kind)


def lookback_floating(S, extreme, T, r, vol, q=0.0, kind="call"):
    b = r - q
    if abs(b) < 1e-10:
        b = 1e-10
    sq = vol * math.sqrt(T)
    k = 2.0 * b / vol ** 2
    if kind == "call":
        m = extreme
        a1 = (math.log(S / m) + (b + 0.5 * vol ** 2) * T) / sq
        a2 = a1 - sq
        return (S * math.exp(-q * T) * N(a1) - m * math.exp(-r * T) * N(a2)
                + S * math.exp(-r * T) / k * ((S / m) ** (-k) * N(-a1 + k * sq) - math.exp(b * T) * N(-a1)))
    M = extreme
    b1 = (math.log(S / M) + (b + 0.5 * vol ** 2) * T) / sq
    b2 = b1 - sq
    return (M * math.exp(-r * T) * N(-b2) - S * math.exp(-q * T) * N(-b1)
            + S * math.exp(-r * T) / k * (-(S / M) ** (-k) * N(b1 - k * sq) + math.exp(b * T) * N(b1)))


def double_barrier_call(S, K, L, U, T, r, vol, q=0.0, terms=10):
    b = r - q
    sq = vol * math.sqrt(T)
    mu = 2.0 * b / vol ** 2 + 1.0
    s1 = s2 = 0.0
    for n in range(-terms, terms + 1):
        d1 = (math.log(S * U ** (2 * n) / (K * L ** (2 * n))) + (b + 0.5 * vol ** 2) * T) / sq
        d2 = (math.log(S * U ** (2 * n) / (U * L ** (2 * n))) + (b + 0.5 * vol ** 2) * T) / sq
        d3 = (math.log(L ** (2 * n + 2) / (K * S * U ** (2 * n))) + (b + 0.5 * vol ** 2) * T) / sq
        d4 = (math.log(L ** (2 * n + 2) / (U * S * U ** (2 * n))) + (b + 0.5 * vol ** 2) * T) / sq
        r1 = (U ** n / L ** n)
        r2 = L ** (n + 1) / (U ** n * S)
        s1 += r1 ** mu * (N(d1) - N(d2)) - r2 ** mu * (N(d3) - N(d4))
        s2 += r1 ** (mu - 2) * (N(d1 - sq) - N(d2 - sq)) - r2 ** (mu - 2) * (N(d3 - sq) - N(d4 - sq))
    return S * math.exp(-q * T) * s1 - K * math.exp(-r * T) * s2


def touch_probability(S, H, T, r, vol, q=0.0):
    mu = r - q - 0.5 * vol ** 2
    sq = vol * math.sqrt(T)
    h = math.log(H / S)
    if H < S:
        return N((h - mu * T) / sq) + math.exp(2 * mu * h / vol ** 2) * N((h + mu * T) / sq)
    return N((-h + mu * T) / sq) + math.exp(2 * mu * h / vol ** 2) * N((-h - mu * T) / sq)


def one_touch(S, H, T, r, vol, q=0.0, cash=1.0):
    return cash * math.exp(-r * T) * touch_probability(S, H, T, r, vol, q)


def no_touch(S, H, T, r, vol, q=0.0, cash=1.0):
    return cash * math.exp(-r * T) - one_touch(S, H, T, r, vol, q, cash)


def geometric_asian(S, K, T, r, vol, q=0.0, n_fixings=None, kind="call"):
    if n_fixings is None:
        mean = math.log(S) + (r - q - 0.5 * vol ** 2) * T / 2.0
        var = vol ** 2 * T / 3.0
    else:
        n = n_fixings
        mean = math.log(S) + (r - q - 0.5 * vol ** 2) * T * (n + 1) / (2.0 * n)
        var = vol ** 2 * T * (n + 1) * (2 * n + 1) / (6.0 * n * n)
    fwd = math.exp(mean + 0.5 * var)
    return float(black_price(fwd, K, T, math.sqrt(var / T), math.exp(-r * T), kind))


def arithmetic_asian_levy(S, K, T, r, vol, q=0.0, n_fixings=12, kind="call"):
    t = T * np.arange(1, n_fixings + 1) / n_fixings
    b = r - q
    m1 = S * np.mean(np.exp(b * t))
    tt = np.minimum.outer(t, t)
    m2 = S ** 2 * np.mean(np.exp(b * np.add.outer(t, t) + vol ** 2 * tt))
    v = math.log(m2 / m1 ** 2)
    return float(black_price(m1, K, T, math.sqrt(v / T), math.exp(-r * T), kind))


def basket_moment_matching(forwards, weights, vols, corr, K, T, df=1.0, kind="call"):
    f = np.asarray(forwards, dtype=float) * np.asarray(weights, dtype=float)
    s = np.asarray(vols, dtype=float)
    c = np.asarray(corr, dtype=float)
    m1 = f.sum()
    m2 = float(f @ (np.exp(np.outer(s, s) * c * T)) @ f)
    return float(black_price(m1, K, T, math.sqrt(math.log(m2 / m1 ** 2) / T), df, kind))


def displaced_diffusion(F, K, T, vol, shift, df=1.0, kind="call"):
    return float(black_price(F + shift, K + shift, T, vol, df, kind))


def cev_call(S, K, T, r, vol, alpha, q=0.0):
    b = r - q
    if abs(b) < 1e-12:
        v = vol ** 2 * T
    else:
        v = vol ** 2 / (2 * b * (alpha - 1)) * (math.exp(2 * b * (alpha - 1) * T) - 1)
    one = 1.0 - alpha
    a = (K * math.exp(-b * T)) ** (2 * one) / (one ** 2 * v)
    bb = 1.0 / one
    c = S ** (2 * one) / (one ** 2 * v)
    return S * math.exp(-q * T) * (1 - ncx2.cdf(a, bb + 2, c)) - K * math.exp(-r * T) * ncx2.cdf(c, bb, a)


def barone_adesi_whaley(S, K, T, r, vol, q=0.0, kind="put"):
    b = r - q
    euro = float(bsm_price(S, K, T, r, vol, q, kind))
    if kind == "call" and b >= r:
        return euro
    M = 2 * r / vol ** 2
    Nn = 2 * b / vol ** 2
    Kt = 1 - math.exp(-r * T)
    if kind == "call":
        q2 = (-(Nn - 1) + math.sqrt((Nn - 1) ** 2 + 4 * M / Kt)) / 2

        def f(s):
            d1 = _d1(s, K, T, b, vol)
            return s - K - float(bsm_price(s, K, T, r, vol, q)) - (1 - math.exp(-q * T) * N(d1)) * s / q2
        s_star = brentq(f, K * 1.0000001, K * 100)
        if S >= s_star:
            return S - K
        A2 = s_star / q2 * (1 - math.exp(-q * T) * N(_d1(s_star, K, T, b, vol)))
        return euro + A2 * (S / s_star) ** q2
    q1 = (-(Nn - 1) - math.sqrt((Nn - 1) ** 2 + 4 * M / Kt)) / 2

    def g(s):
        d1 = _d1(s, K, T, b, vol)
        return K - s - float(bsm_price(s, K, T, r, vol, q, "put")) + (1 - math.exp(-q * T) * N(-d1)) * s / q1
    s_star = brentq(g, K * 1e-6, K * 0.9999999)
    if S <= s_star:
        return K - S
    A1 = -s_star / q1 * (1 - math.exp(-q * T) * N(-_d1(s_star, K, T, b, vol)))
    return euro + A1 * (S / s_star) ** q1


def _bs2002_phi(S, T, gamma, H, I, r, b, vol):
    lam = -r + gamma * b + 0.5 * gamma * (gamma - 1) * vol ** 2
    d = -(math.log(S / H) + (b + (gamma - 0.5) * vol ** 2) * T) / (vol * math.sqrt(T))
    kappa = 2 * b / vol ** 2 + 2 * gamma - 1
    return math.exp(lam * T) * S ** gamma * (N(d) - (I / S) ** kappa * N(d - 2 * math.log(I / S) / (vol * math.sqrt(T))))


def _bs2002_psi(S, T2, gamma, H, I2, I1, t1, r, b, vol):
    e1 = (math.log(S / I1) + (b + (gamma - 0.5) * vol ** 2) * t1) / (vol * math.sqrt(t1))
    e2 = (math.log(I2 ** 2 / (S * I1)) + (b + (gamma - 0.5) * vol ** 2) * t1) / (vol * math.sqrt(t1))
    e3 = (math.log(S / I1) - (b + (gamma - 0.5) * vol ** 2) * t1) / (vol * math.sqrt(t1))
    e4 = (math.log(I2 ** 2 / (S * I1)) - (b + (gamma - 0.5) * vol ** 2) * t1) / (vol * math.sqrt(t1))
    f1 = (math.log(S / H) + (b + (gamma - 0.5) * vol ** 2) * T2) / (vol * math.sqrt(T2))
    f2 = (math.log(I2 ** 2 / (S * H)) + (b + (gamma - 0.5) * vol ** 2) * T2) / (vol * math.sqrt(T2))
    f3 = (math.log(I1 ** 2 / (S * H)) + (b + (gamma - 0.5) * vol ** 2) * T2) / (vol * math.sqrt(T2))
    f4 = (math.log(S * I1 ** 2 / (H * I2 ** 2)) + (b + (gamma - 0.5) * vol ** 2) * T2) / (vol * math.sqrt(T2))
    rho = math.sqrt(t1 / T2)
    lam = -r + gamma * b + 0.5 * gamma * (gamma - 1) * vol ** 2
    kappa = 2 * b / vol ** 2 + 2 * gamma - 1
    return math.exp(lam * T2) * S ** gamma * (
        _bvn(-e1, -f1, rho) - (I2 / S) ** kappa * _bvn(-e2, -f2, rho)
        - (I1 / S) ** kappa * _bvn(-e3, -f3, -rho) + (I1 / I2) ** kappa * _bvn(-e4, -f4, -rho))


def _bs2002_call(S, K, T, r, b, vol):
    if b >= r:
        return float(bsm_price(S, K, T, r, vol, r - b))
    t1 = 0.5 * (math.sqrt(5) - 1) * T
    beta = (0.5 - b / vol ** 2) + math.sqrt((b / vol ** 2 - 0.5) ** 2 + 2 * r / vol ** 2)
    b_inf = beta / (beta - 1) * K
    b0 = max(K, r / (r - b) * K)
    h1 = -(b * t1 + 2 * vol * math.sqrt(t1)) * K ** 2 / ((b_inf - b0) * b0)
    h2 = -(b * T + 2 * vol * math.sqrt(T)) * K ** 2 / ((b_inf - b0) * b0)
    I1 = b0 + (b_inf - b0) * (1 - math.exp(h1))
    I2 = b0 + (b_inf - b0) * (1 - math.exp(h2))
    if S >= I2:
        return S - K
    a1 = (I1 - K) * I1 ** (-beta)
    a2 = (I2 - K) * I2 ** (-beta)
    return (a2 * S ** beta - a2 * _bs2002_phi(S, t1, beta, I2, I2, r, b, vol)
            + _bs2002_phi(S, t1, 1, I2, I2, r, b, vol) - _bs2002_phi(S, t1, 1, I1, I2, r, b, vol)
            - K * _bs2002_phi(S, t1, 0, I2, I2, r, b, vol) + K * _bs2002_phi(S, t1, 0, I1, I2, r, b, vol)
            + a1 * _bs2002_phi(S, t1, beta, I1, I2, r, b, vol) - a1 * _bs2002_psi(S, T, beta, I1, I2, I1, t1, r, b, vol)
            + _bs2002_psi(S, T, 1, I1, I2, I1, t1, r, b, vol) - _bs2002_psi(S, T, 1, K, I2, I1, t1, r, b, vol)
            - K * _bs2002_psi(S, T, 0, I1, I2, I1, t1, r, b, vol) + K * _bs2002_psi(S, T, 0, K, I2, I1, t1, r, b, vol))


def bjerksund_stensland_2002(S, K, T, r, vol, q=0.0, kind="put"):
    b = r - q
    if kind == "call":
        return _bs2002_call(S, K, T, r, b, vol)
    return _bs2002_call(K, S, T, r - b, -b, vol)
