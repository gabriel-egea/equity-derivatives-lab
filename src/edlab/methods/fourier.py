import math

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as gamma_fn


def _levy(psi, T):
    drift = psi(np.array([-1j]))[0]

    def phi(u):
        u = np.asarray(u, dtype=complex)
        return np.exp(T * (psi(u) - 1j * u * drift))
    return phi


def cf_black(vol, T):
    return _levy(lambda u: -0.5 * vol ** 2 * u ** 2, T)


def cf_merton(vol, lam, mu_j, sigma_j, T):
    return _levy(lambda u: -0.5 * vol ** 2 * u ** 2 + lam * (np.exp(1j * u * mu_j - 0.5 * sigma_j ** 2 * u ** 2) - 1.0), T)


def cf_variance_gamma(sigma, nu, theta, T):
    return _levy(lambda u: -np.log(1.0 - 1j * u * theta * nu + 0.5 * sigma ** 2 * nu * u ** 2) / nu, T)


def cf_nig(alpha, beta, delta, T):
    return _levy(lambda u: -delta * (np.sqrt(alpha ** 2 - (beta + 1j * u) ** 2) - math.sqrt(alpha ** 2 - beta ** 2)), T)


def cf_cgmy(C, G, M, Y, T):
    g = gamma_fn(-Y)
    return _levy(lambda u: C * g * ((M - 1j * u) ** Y - M ** Y + (G + 1j * u) ** Y - G ** Y), T)


def cf_heston(kappa, theta, xi, rho, v0, T):
    def phi(u):
        u = np.asarray(u, dtype=complex)
        b = kappa - rho * xi * 1j * u
        d = np.sqrt(b ** 2 + xi ** 2 * (u ** 2 + 1j * u))
        g = (b - d) / (b + d)
        e = np.exp(-d * T)
        C = kappa * theta / xi ** 2 * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
        D = (b - d) / xi ** 2 * (1.0 - e) / (1.0 - g * e)
        return np.exp(C + D * v0)
    return phi


def cf_bates(kappa, theta, xi, rho, v0, lam, mu_j, sigma_j, T):
    h = cf_heston(kappa, theta, xi, rho, v0, T)
    j = _levy(lambda u: lam * (np.exp(1j * u * mu_j - 0.5 * sigma_j ** 2 * u ** 2) - 1.0), T)
    return lambda u: h(u) * j(u)


def cumulants(phi, h=1e-2, h4=5e-2):
    lp = lambda u: np.log(phi(np.array([u], dtype=complex))[0])
    l0 = lp(0.0)
    l1, lm1 = lp(h), lp(-h)
    c1 = ((l1 - lm1) / (2 * h) / 1j).real
    c2 = -((l1 - 2 * l0 + lm1) / h ** 2).real
    a1, am1, a2, am2 = lp(h4), lp(-h4), lp(2 * h4), lp(-2 * h4)
    c4 = ((a2 - 4 * a1 + 6 * l0 - 4 * am1 + am2) / h4 ** 4).real
    return c1, c2, c4


def cos_price(phi, F, K, T, df=1.0, kind="call", N=256, L=12.0, bounds=None):
    K = np.atleast_1d(np.asarray(K, dtype=float))
    x = np.log(F / K)
    if bounds is None:
        c1, c2, c4 = cumulants(phi)
        width = L * math.sqrt(abs(c2) + min(math.sqrt(abs(c4)), 5.0 * abs(c2)))
        a, b = c1 - width, c1 + width
    else:
        a, b = bounds
    k = np.arange(N)
    u = k * np.pi / (b - a)
    chi = (np.cos(u * a) - math.exp(a) - u * np.sin(u * a)) / (1.0 + u ** 2)
    psi = np.where(k == 0, -a, -np.sin(u * a) / np.where(k == 0, 1.0, u))
    Vk = 2.0 / (b - a) * (-chi + psi)
    phis = phi(u)
    terms = np.real(phis[None, :] * np.exp(1j * u[None, :] * (x[:, None] - a))) * Vk[None, :]
    terms[:, 0] *= 0.5
    put = df * K * terms.sum(axis=1)
    if kind == "put":
        return put
    return put + df * (F - K)


def lewis_price(phi, F, K, T, df=1.0):
    out = []
    for strike in np.atleast_1d(K):
        k = math.log(F / strike)
        f = lambda u: (np.exp(1j * u * k) * phi(np.array([u - 0.5j]))[0]).real / (u * u + 0.25)
        integral, _ = quad(f, 0.0, np.inf, limit=2000, epsabs=1e-12, epsrel=1e-10)
        out.append(df * (F - math.sqrt(F * strike) / math.pi * integral))
    return np.array(out)


def carr_madan_fft(phi, F, T, df=1.0, alpha=1.5, N=4096, eta=0.25):
    lam = 2.0 * np.pi / (N * eta)
    b = N * lam / 2.0
    v = np.arange(N) * eta
    k = -b + lam * np.arange(N)
    psi = df * phi(v - (alpha + 1.0) * 1j) / (alpha ** 2 + alpha - v ** 2 + 1j * (2.0 * alpha + 1.0) * v)
    simpson = (3.0 + (-1.0) ** (np.arange(N) + 1)) / 3.0
    simpson[0] = 1.0 / 3.0
    x = np.exp(1j * b * v) * psi * eta * simpson
    calls = np.real(np.fft.fft(x)) * np.exp(-alpha * k) / np.pi
    return F * np.exp(k), F * calls


def fft_price(phi, F, K, T, df=1.0, **kw):
    strikes, calls = carr_madan_fft(phi, F, T, df, **kw)
    return np.interp(np.log(np.atleast_1d(K)), np.log(strikes), calls)


def cf_kou(vol, lam, p, eta1, eta2, T):
    return _levy(lambda u: -0.5 * vol ** 2 * u ** 2 + lam * (p * eta1 / (eta1 - 1j * u) + (1 - p) * eta2 / (eta2 + 1j * u) - 1.0), T)


def frft(x, a):
    x = np.asarray(x, complex)
    n = len(x)
    j = np.arange(n)
    w = np.exp(-1j * np.pi * a * j * j)
    y = np.concatenate([x * w, np.zeros(n)])
    kernel = np.concatenate([np.exp(1j * np.pi * a * j * j), np.zeros(1), np.exp(1j * np.pi * a * (n - np.arange(1, n)) ** 2)])
    conv = np.fft.ifft(np.fft.fft(y) * np.fft.fft(kernel))
    return w * conv[:n]


def carr_madan_frft(phi, F, T, df=1.0, alpha=1.5, N=256, eta=0.25, k_min=-0.5, k_max=0.3):
    lam = (k_max - k_min) / (N - 1)
    v = np.arange(N) * eta
    k = k_min + lam * np.arange(N)
    psi = df * phi(v - (alpha + 1.0) * 1j) / (alpha ** 2 + alpha - v ** 2 + 1j * (2.0 * alpha + 1.0) * v)
    simpson = (3.0 + (-1.0) ** (np.arange(N) + 1)) / 3.0
    simpson[0] = 1.0 / 3.0
    x = np.exp(-1j * k_min * v) * psi * eta * simpson
    calls = np.real(frft(x, eta * lam / (2 * np.pi))) * np.exp(-alpha * k) / np.pi
    return F * np.exp(k), F * calls
