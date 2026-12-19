import math

import numpy as np
from scipy.special import ndtr


class Tape:
    def __init__(self):
        self.nodes = []

    def var(self, value):
        return Var(np.asarray(value, float), self, ())

    def gradient(self, out, wrt):
        grads = {id(out): np.ones_like(out.value)}
        for node in reversed(self.nodes):
            g = grads.get(id(node))
            if g is None:
                continue
            for parent, fn in node.parents:
                contrib = fn(g)
                contrib = _unbroadcast(contrib, parent.value.shape)
                grads[id(parent)] = grads[id(parent)] + contrib if id(parent) in grads else contrib
        return [grads.get(id(w), np.zeros_like(w.value)) for w in wrt]


def _unbroadcast(g, shape):
    g = np.asarray(g, float)
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, n in enumerate(shape):
        if n == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)


def _lift(x, tape):
    return x if isinstance(x, Var) else Var(np.asarray(x, float), tape, (), record=False)


class Var:
    __array_priority__ = 1000

    def __init__(self, value, tape, parents, record=True):
        self.value = value
        self.tape = tape
        self.parents = parents
        if record:
            tape.nodes.append(self)

    def __add__(self, o):
        o = _lift(o, self.tape)
        return Var(self.value + o.value, self.tape, ((self, lambda g: g), (o, lambda g: g)))

    __radd__ = __add__

    def __sub__(self, o):
        o = _lift(o, self.tape)
        return Var(self.value - o.value, self.tape, ((self, lambda g: g), (o, lambda g: -g)))

    def __rsub__(self, o):
        return _lift(o, self.tape) - self

    def __mul__(self, o):
        o = _lift(o, self.tape)
        a, b = self.value, o.value
        return Var(a * b, self.tape, ((self, lambda g: g * b), (o, lambda g: g * a)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _lift(o, self.tape)
        a, b = self.value, o.value
        return Var(a / b, self.tape, ((self, lambda g: g / b), (o, lambda g: -g * a / b ** 2)))

    def __rtruediv__(self, o):
        return _lift(o, self.tape) / self

    def __neg__(self):
        return Var(-self.value, self.tape, ((self, lambda g: -g),))

    def __pow__(self, p):
        a = self.value
        return Var(a ** p, self.tape, ((self, lambda g: g * p * a ** (p - 1)),))

    def __getitem__(self, idx):
        shape = self.value.shape

        def back(g):
            out = np.zeros(shape)
            np.add.at(out, idx, g)
            return out
        return Var(self.value[idx], self.tape, ((self, back),))


def exp(x):
    v = np.exp(x.value)
    return Var(v, x.tape, ((x, lambda g: g * v),))


def log(x):
    a = x.value
    return Var(np.log(a), x.tape, ((x, lambda g: g / a),))


def sqrt(x):
    v = np.sqrt(x.value)
    return Var(v, x.tape, ((x, lambda g: g * 0.5 / v),))


def norm_cdf(x):
    a = x.value
    return Var(ndtr(a), x.tape, ((x, lambda g: g * np.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)),))


def relu(x):
    a = x.value
    return Var(np.maximum(a, 0.0), x.tape, ((x, lambda g: g * (a > 0)),))


def mean(x, axis=None):
    a = x.value
    n = a.size if axis is None else a.shape[axis]

    def back(g):
        g = np.asarray(g, float)
        if axis is None:
            return np.full(a.shape, g / n)
        return np.repeat(np.expand_dims(g, axis), a.shape[axis], axis=axis) / n
    return Var(a.mean(axis=axis), x.tape, ((x, back),))


def total(x, axis=None):
    a = x.value

    def back(g):
        g = np.asarray(g, float)
        if axis is None:
            return np.full(a.shape, g)
        return np.repeat(np.expand_dims(g, axis), a.shape[axis], axis=axis)
    return Var(a.sum(axis=axis), x.tape, ((x, back),))


def cumsum(x, axis=-1):
    a = x.value
    return Var(np.cumsum(a, axis=axis), x.tape, ((x, lambda g: np.flip(np.cumsum(np.flip(g, axis=axis), axis=axis), axis=axis)),))


def matmul_const(x, M):
    return Var(x.value @ M, x.tape, ((x, lambda g: g @ M.T),))


def black_scholes_aad(S, K, T, r, q, vol, kind="call"):
    tape = Tape()
    s, t, rr, qq, v = (tape.var(x) for x in (S, T, r, q, vol))
    sq = sqrt(t)
    d1 = (log(s / K) + (rr - qq + 0.5 * v * v) * t) / (v * sq)
    d2 = d1 - v * sq
    if kind == "call":
        price = s * exp(-qq * t) * norm_cdf(d1) - K * exp(-rr * t) * norm_cdf(d2)
    else:
        price = K * exp(-rr * t) * norm_cdf(-d2) - s * exp(-qq * t) * norm_cdf(-d1)
    g = tape.gradient(price, [s, t, rr, qq, v])
    return float(price.value), {"delta": float(g[0]), "theta_per_year": -float(g[1]), "rho": float(g[2]), "dq": float(g[3]), "vega": float(g[4])}


def asian_mc_aad(S0, r, q, bucket_vols, step_bucket, dt, K, n_paths, seed=0, fixing_every=1):
    rng = np.random.default_rng(seed)
    n_steps = len(step_bucket)
    z = rng.standard_normal((n_paths // 2, n_steps))
    z = np.vstack([z, -z])
    tape = Tape()
    s0, rr, qq, vols = tape.var(S0), tape.var(r), tape.var(q), tape.var(bucket_vols)
    v = vols[np.asarray(step_bucket)]
    inc = (rr - qq) * dt - 0.5 * v * v * dt + v * math.sqrt(dt) * z
    logs = cumsum(inc, axis=1)
    idx = np.arange(fixing_every - 1, n_steps, fixing_every)
    path = s0 * exp(logs[:, idx])
    avg = mean(path, axis=1)
    T = n_steps * dt
    price = exp(-rr * T) * mean(relu(avg - K))
    g = tape.gradient(price, [s0, rr, qq, vols])
    return float(price.value), {"delta": float(g[0]), "rho": float(g[1]), "dq": float(g[2]), "bucket_vegas": np.asarray(g[3], float)}


def asian_mc_price(S0, r, q, bucket_vols, step_bucket, dt, K, n_paths, seed=0, fixing_every=1):
    rng = np.random.default_rng(seed)
    n_steps = len(step_bucket)
    z = rng.standard_normal((n_paths // 2, n_steps))
    z = np.vstack([z, -z])
    v = np.asarray(bucket_vols, float)[np.asarray(step_bucket)]
    logs = np.cumsum((r - q) * dt - 0.5 * v * v * dt + v * math.sqrt(dt) * z, axis=1)
    idx = np.arange(fixing_every - 1, n_steps, fixing_every)
    avg = (S0 * np.exp(logs[:, idx])).mean(axis=1)
    return float(math.exp(-r * n_steps * dt) * np.maximum(avg - K, 0.0).mean())
