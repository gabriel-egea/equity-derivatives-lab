from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlackScholesModel:
    spot: float
    rate: float
    vol: float
    div: float = 0.0

    def forward(self, t):
        return self.spot * np.exp((self.rate - self.div) * t)

    def discount(self, t):
        return np.exp(-self.rate * t)

    def terminal(self, t, z):
        z = np.asarray(z, dtype=float)
        return self.spot * np.exp((self.rate - self.div - 0.5 * self.vol ** 2) * t + self.vol * np.sqrt(t) * z)
