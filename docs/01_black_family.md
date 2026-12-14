# 01. The Black family: Black-Scholes-Merton, Black-76, Bachelier

Roadmap: Part 1 (closed forms). Code: `src/edlab/formulas/black.py`, `src/edlab/formulas/bachelier.py`. Tests: `tests/test_black_family.py`. Experiment: `experiments/e01_bachelier_smile.py`.

## Questions

1. What are the three closed forms every options desk uses, and how do they relate?
2. Are the Greeks correct, up to order 3?
3. What does a market where the normal volatility is flat look like through Black-Scholes?

## Method

**One formula, written on the forward.** Under the risk-neutral measure, the price of a European option is the discounted expectation of its payoff. With a lognormal forward this gives Black-76:

    C = DF · [F·N(d1) − K·N(d2)],   d1 = [ln(F/K) + σ²T/2] / (σ√T),   d2 = d1 − σ√T

Black-Scholes-Merton is Black-76 with F = S·e^{(r−q)T} and DF = e^{−rT}. Writing everything on the forward is how desks work: the forward carries the rate, the dividends and the borrow, and the volatility carries the rest.

**Bachelier** assumes the forward moves by normal increments of size σ_N·√T, in price units:

    C = DF · [(F − K)·N(d) + σ_N·√T·n(d)],   d = (F − K) / (σ_N√T)

It allows negative prices and strikes. It is the standard model on rates, and it is the natural benchmark for short-dated equity options, where the lognormal and normal distributions are close.

**Greeks.** `bsm_greeks` returns 15 sensitivities: delta, gamma, vega, theta, rho, epsilon (dividend rho), vanna, volga, charm, dual delta, dual gamma, speed, zomma, color, ultima. All time Greeks are derivatives with respect to calendar time t, so theta, charm and color are negative of the derivative with respect to maturity.

## Validation

| Test | What it proves |
|---|---|
| Reference prices | 10.4506 / 5.5735 (S = K = 100, T = 1, r = 5%, σ = 20%) and Hull's textbook example 4.7594 / 0.8086 |
| Put-call parity on 216 parameter sets | C − P = S·e^{−qT} − K·e^{−rT} to 1e−10 |
| No-arbitrage bounds on 216 sets | (S·e^{−qT} − K·e^{−rT})⁺ ≤ C ≤ S·e^{−qT} |
| Monte Carlo, 2 million draws | the closed form lies within 3 standard errors of the simulated price |
| Martingale test | E[e^{−rT}S_T] = S·e^{−qT}; fails if the Itô correction −σ²/2 is missing |
| Each Greek vs the derivative of the Greek below it | 15 Greeks x 3 points x call and put, by central finite differences |
| Bachelier | ATM formula DF·σ_N·√(T/2π), parity with negative strikes, Greeks by finite differences, convergence to Black at small σ√T |

The tests were themselves checked by injecting three classic errors (wrong sign of color, of charm, of the rate term in the put theta). Each one breaks between 3 and 6 tests.

## Observation: a flat normal vol is a negative skew in Black terms

The normal volatility is calibrated so that Bachelier and Black give the same ATM price at 20% Black vol. The Bachelier prices across strikes are then converted back into Black implied vols.

![Black implied vol of Bachelier prices](../results/e01_bachelier_smile.png)

The three curves lie on top of each other: this skew does not depend on maturity.

| Strike | 1 week | 3 months | 1 year |
|---|---|---|---|
| 80 | 22.31% | 22.32% | 22.32% |
| 90 | 21.07% | 21.07% | 21.08% |
| 100 | 20.00% | 20.00% | 20.00% |
| 110 | 19.06% | 19.06% | 19.06% |
| 120 | 18.23% | 18.23% | 18.23% |
| 90 − 110 skew | 2.01 pts | 2.01 pts | 2.02 pts |

The shape follows σ_Black(K) ≈ σ_N · ln(F/K) / (F − K), which matches the exact values to within 0.05 vol points. A fixed move in price units is a larger percentage move for a low strike, hence a higher lognormal vol.

## A numerical trap met on the way

The first version inverted call prices at every strike. For the one-week expiry, every strike below 79 came back with an implied vol of zero: a deep in-the-money call is worth its intrinsic value plus a time value of order 1e−20, which disappears in floating-point rounding, so no volatility can be recovered from it. The fix used on every desk: always invert the out-of-the-money option (puts below the forward, calls above), and solve on the logarithm of the price. This is the first item of Part 6.

## What a trader takes away

- Part of the equity skew is only a change of units: a market moving in roughly constant price steps already shows about 2 vol points of 90/110 skew in Black terms, at every maturity.
- The rest of the skew (crash risk, spot-vol correlation) has to come from the dynamics. On equity indices the observed short-dated skew is usually much steeper than 2 points and grows as maturity shrinks, which no rescaling of units produces. This is measured on real data in Part 8.
- Quote and think on the forward. Dividends and borrow enter through F only; once F is right, the same Black formula serves every underlying.
