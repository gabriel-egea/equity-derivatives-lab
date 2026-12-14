from edlab.formulas.black import bsm_greeks, bsm_price
from edlab.models.black_scholes import BlackScholesModel
from edlab.products.vanilla import EuropeanOption


def price(option: EuropeanOption, model: BlackScholesModel) -> float:
    return bsm_price(model.spot, option.strike, option.expiry, model.rate, model.vol, model.div, option.kind)


def greeks(option: EuropeanOption, model: BlackScholesModel) -> dict:
    return bsm_greeks(model.spot, option.strike, option.expiry, model.rate, model.vol, model.div, option.kind)
