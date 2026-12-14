import numpy as np

_SIGNS = {"call": 1.0, "put": -1.0}


def option_sign(kind):
    if kind not in _SIGNS:
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return _SIGNS[kind]


def as_arrays(*values):
    return np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in values))


def scalar_or_array(x):
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x
