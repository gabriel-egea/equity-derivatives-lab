from dataclasses import dataclass

import numpy as np

from edlab.formulas._common import option_sign


@dataclass(frozen=True)
class EuropeanOption:
    strike: float
    expiry: float
    kind: str = "call"

    def __post_init__(self):
        option_sign(self.kind)

    def payoff(self, spot):
        return np.maximum(option_sign(self.kind) * (np.asarray(spot, dtype=float) - self.strike), 0.0)
