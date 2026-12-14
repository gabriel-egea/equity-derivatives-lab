# 06. Monte Carlo, barrier options and the cost of choosing one volatility

Roadmap: Part 4 (Monte Carlo) and Part 1 (barrier closed forms). Code: `src/edlab/methods/montecarlo.py`, `src/edlab/formulas/barrier.py`. Tests: `tests/test_monte_carlo.py`, `tests/test_barrier_formulas.py`. Experiment: `experiments/e06_monte_carlo.py`.

## Questions

1. Which variance-reduction techniques pay off, and by how much?
2. How large is the bias of discretely monitored barriers, and how do the two classic corrections compare?
3. On the real SPX smile, how much does the price of a barrier option depend on the volatility you pick?

## Methods

- **Paths.** Exact GBM (log-increments), Euler and Milstein schemes for comparison.
- **Variance reduction.** Antithetic pairs (standard error computed on pair means), regression control variates with any number of controls, scrambled Sobol sequences with an optional Brownian-bridge construction that puts the most important dimension (the terminal value) on the first Sobol coordinate.
- **Greeks.** Pathwise delta, e^{−rT}·1{S_T > K}·S_T/S, and likelihood-ratio delta, e^{−rT}·payoff·Z/(Sσ√T). The second one works for digitals, whose payoff has zero derivative almost everywhere.
- **Barriers.** Closed forms (Reiner-Rubinstein, all eight cases, with dividends). For discrete simulation, two corrections: Broadie-Glasserman-Kou, which moves the barrier towards the spot by e^{∓0.5826σ√Δt}, and the Brownian bridge, which multiplies the payoff by the probability that the path did not cross between two dates, 1 − exp(−2·ln(S_i/H)·ln(S_{i+1}/H)/(σ²Δt)).

## Validation

| Test | Result |
|---|---|
| European call, plain / antithetic / control variate | inside the 3.5 standard-error band |
| Control variate on a known linear model | β and the standard error match √(1 − ρ²) theory to 2% |
| Sobol vs pseudo-random, 2¹⁴ paths, 20 seeds | Sobol RMSE below 20% of the pseudo-random one |
| Brownian bridge construction | covariance min(s, t) recovered |
| Strong error order (σ = 50%, 16 to 256 steps) | Euler 0.5, Milstein 1.0 |
| Pathwise and likelihood-ratio deltas | both unbiased; pathwise has the lower variance |
| Likelihood-ratio delta of a digital | matches the closed form |
| Barrier formulas | in + out = vanilla in all 24 cases; far barrier gives the vanilla |
| Bridge-corrected Monte Carlo vs closed form | within 4 standard errors, which validates the closed form independently |
| Mutations: bridge exponent 2 → 1; Itô correction removed | 3 and 8 tests fail |

The barrier tests caught a real bug: the first version moved the BGK barrier away from the spot, making the error worse (3.16 against a true 2.13, raw simulation 2.61). Moving it towards the spot gives 2.11.

## Discrete monitoring bias (S = 100, K = 100, T = 1, σ = 25%, 50 dates)

| Barrier | Continuous formula | Raw simulation | BGK | Brownian bridge |
|---|---|---|---|---|
| Up-and-out call, H = 130 | 2.134 | 2.611 (+22%) | 2.114 | 2.145 |
| Down-and-out put, H = 85 | 0.417 | 0.611 (+47%) | 0.400 | 0.417 |
| Down-and-in put, H = 85 | 7.810 | 7.597 | 7.807 | 7.791 |

A simulation that only looks at the path on 50 dates misses crossings in between, so knock-outs are too expensive and knock-ins too cheap. The bias falls only like √Δt.

## Real data: the SPX three-month down-and-in put

Inputs: forward 7,076.16, rate 4.84%, dividend yield 1.2%, T = 95 days, strike at the forward, barrier at 80% of the forward. Volatilities read on the SVI smile of note 04.

| Volatility used | Vol | Continuous formula | Daily monitoring (63 dates) | Vanilla put |
|---|---|---|---|---|
| ATM | 19.5% | 39.5 | 34.1 | 276.9 |
| At 90% of the forward | 25.9% | 144.9 | 129.9 | 368.0 |
| At the barrier (80%) | 33.0% | 292.5 | 270.1 | 468.3 |

**The price changes by a factor of seven depending on which point of the smile you read the volatility from.** None of them is right: the knock-in depends on the volatility the index will have when it falls towards the barrier, which is high, and on the volatility around the strike after the hit, which is lower. A single Black-Scholes volatility cannot represent both. This is the motivation for local and stochastic volatility models (Part 9), and the reason desks hold model reserves on barrier products.

Daily monitoring lowers the knock-in by 8% to 14% compared with continuous monitoring.

## Efficiency of variance reduction (ATM SPX put, 2¹⁶ paths, 30 seeds)

| Method | RMSE (index pts) | Time | Speed-up at equal accuracy |
|---|---|---|---|
| Plain | 1.38 | 2.0 ms | 1 |
| Antithetic | 1.02 | 1.5 ms | 2.4 |
| Control variate (S_T) | 0.77 | 3.3 ms | 1.9 |
| Sobol | 0.0013 | 3.6 ms | very large |

The Sobol gain is extreme here because a European option is a one-dimensional problem. On path-dependent products with hundreds of dimensions the gain is much smaller and depends on putting the important directions first, which is what the Brownian-bridge construction does.

## What a trader takes away

- Discretely monitored barriers are not continuous ones: correct them (Brownian bridge or BGK) or simulate every monitoring date.
- A barrier priced with "the" Black-Scholes volatility is meaningless on a skewed index; the choice of vol moves the price by a factor of seven here.
- Antithetics are almost free; control variates need a well-correlated control; quasi-Monte Carlo shines on low effective dimension.
