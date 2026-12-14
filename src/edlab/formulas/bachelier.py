import numpy as np
from scipy.stats import norm

from ._common import as_arrays, option_sign, scalar_or_array


def bachelier_price(F, K, T, normal_vol, df=1.0, kind="call"):
    w = option_sign(kind)
    F, K, T, normal_vol, df = as_arrays(F, K, T, normal_vol, df)
    s = normal_vol * np.sqrt(T)
    intrinsic = df * np.maximum(w * (F - K), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (F - K) / s
        price = df * (w * (F - K) * norm.cdf(w * d) + s * norm.pdf(d))
    return scalar_or_array(np.where(s > 0, price, intrinsic))


def bachelier_greeks(F, K, T, normal_vol, df=1.0, kind="call"):
    w = option_sign(kind)
    F, K, T, normal_vol, df = as_arrays(F, K, T, normal_vol, df)
    s = normal_vol * np.sqrt(T)
    d = (F - K) / s
    greeks = {
        "price": bachelier_price(F, K, T, normal_vol, df, kind),
        "delta": df * w * norm.cdf(w * d),
        "gamma": df * norm.pdf(d) / s,
        "vega": df * np.sqrt(T) * norm.pdf(d),
    }
    return {k: scalar_or_array(v) for k, v in greeks.items()}
