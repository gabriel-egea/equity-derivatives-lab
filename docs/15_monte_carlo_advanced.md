# 15. Advanced Monte Carlo: Heston schemes, American options, variance reduction, correlation repair

Roadmap: Part 4 (advanced items). Code: `src/edlab/methods/montecarlo_adv.py`. Tests: `tests/test_montecarlo_adv.py`. Experiment: `experiments/e15_monte_carlo_advanced.py`.

## Questions

1. How many time steps does a Heston simulation need, with a naive Euler scheme and with Andersen's QE scheme, on the parameters calibrated to the SPX?
2. How close does Longstaff-Schwartz get to the true American price, and how tight is the dual upper bound?
3. How many paths does importance sampling save on deep out-of-the-money SPX puts?
4. What to do with a correlation matrix that is not a correlation matrix?

## Tools

| Function | Content |
|---|---|
| `heston_paths` | Full-truncation Euler, or Andersen's (2008) quadratic-exponential scheme for the variance with the matching log-spot discretization; also returns the integrated variance |
| `heston_conditional_call` | Conditional Monte Carlo (Willard, Romano-Touzi): given the variance path, the call is a Black-Scholes price with an adjusted spot and vol |
| `longstaff_schwartz_fit`, `longstaff_schwartz_apply` | Regression on Laguerre polynomials of in-the-money paths; the exercise rule is applied to fresh paths to get an unbiased lower bound |
| `andersen_broadie_upper` | Dual upper bound from the martingale implied by the lower-bound policy, with nested simulations |
| `nearest_correlation` | Higham's (2002) alternating projections with Dykstra's correction |
| `importance_sampled_put`, `stratified_normals`, `moment_matched_normals` | Variance reduction |

## Validation

| Test | Result |
|---|---|
| QE with 4 steps vs COS | within 0.06; full truncation errs more than 5 times as much |
| QE variance | never negative; mean follows θ + (v₀ − θ)e^{−κT}; the forward is a martingale |
| Conditional Monte Carlo | unbiased vs COS, standard deviation reduced |
| Longstaff-Schwartz, 50 dates | within 0.06 of the PDE American put, below it |
| Bermudan bounds | European < lower bound < upper bound, gap below 0.25 |
| Higham | PSD, unit diagonal, closer than eigenvalue clipping; reproduces Higham's own example (0.7607, 0.1573) |
| Importance sampling | unbiased, standard error ten times smaller on a 60% put |
| Stratification | error spread ten times smaller |
| Mutations (QE coefficient sign, conditional spot sign, exercise rule reversed, Dykstra correction removed, likelihood ratio inverted, martingale removed) | each detected; Dykstra only after adding Higham's example |

## 1. Heston on the SPX calibration (3-month, κ = 20, ξ = 3.26, Feller ratio 0.10)

The parameters calibrated in doc 13 violate the Feller condition by a factor of ten: the variance hits zero constantly. This is the hard case for simulation, and it is the realistic one for equity indices.

| Scheme | Steps | 80% put | 90% put | ATM | 110% call | Time (100k paths) |
|---|---|---|---|---|---|---|
| Full-truncation Euler | 4 | +6.2 | +6.9 | +8.5 | +10.7 | 0.02 s |
| | 13 (weekly) | +1.9 | +2.1 | +2.3 | +2.8 | 0.06 s |
| | 63 (daily) | +0.2 | +0.3 | +0.3 | +0.4 | 0.25 s |
| | 252 | +0.1 | +0.1 | −0.1 | 0.0 | 1.0 s |
| **QE** | 4 | −0.3 | 0.0 | −1.5 | +0.4 | 0.02 s |
| | 13 | −0.2 | −0.2 | −0.3 | 0.0 | 0.07 s |
| | 63 | +0.2 | +0.1 | 0.0 | 0.0 | 0.36 s |

Errors in vol points against the COS price. Monte Carlo noise is about ±0.2 points. With weekly steps, Euler overprices the ATM option by 2.3 vol points; QE is already at the noise level. Euler needs daily steps, so about five times the cost, to reach what QE does weekly.

Conditional Monte Carlo cuts the variance by a factor of 2.2 (80% put) to 118 (110% call): once the variance path is known, the only noise left is the part of the spot shock uncorrelated with volatility, which is a small fraction when ρ = −0.74.

## 2. SPY American puts (spot 702.6, March 2027)

| Strike | PDE American | European | LSM, 64 dates | Share of the early-exercise premium captured | Weekly Bermudan: lower / upper |
|---|---|---|---|---|---|
| 90% | 10.030 | 9.953 | 10.021 ± 0.051 | 89% | 9.944 / 10.085 |
| 100% | 26.382 | 25.983 | 26.322 ± 0.070 | 85% | 26.207 / 26.613 |
| 110% | 70.938 | 68.191 | 70.915 ± 0.052 | 99% | 70.850 / 71.706 |

Longstaff-Schwartz recovers 85 to 99% of the early-exercise premium. The missing part comes from the suboptimal exercise rule (the regression) and from exercising on 64 dates instead of continuously. The duality gap, the distance between the bounds, measures how far from optimal the rule could be. It is 0.14 to 0.86, and it widens deep in the money: there, the nested simulations of the upper bound are noisy, and the noise biases the upper bound upward. Tightening it costs more inner paths.

## 3. Importance sampling on deep out-of-the-money SPX puts (March 2027, 100,000 paths)

| Strike / forward | SVI vol | Exact | Plain MC (s.e.) | Importance sampled (s.e.) | Paths saved |
|---|---|---|---|---|---|
| 80% | 33.0% | 45.09 | 44.44 (0.54) | 45.34 (0.16) | 12x |
| 70% | 40.4% | 20.41 | 19.93 (0.36) | 20.52 (0.07) | 24x |
| 60% | 48.2% | 9.17 | 8.94 (0.23) | 9.22 (0.03) | 48x |
| 50% | 56.6% | 3.85 | 3.79 (0.14) | 3.87 (0.015) | 94x |

Shifting the Gaussian draw so that paths end near the strike, and reweighting by the likelihood ratio, saves 12 to 94 times the paths. The deeper the tail, the larger the gain. Tail risk, crash puts and VaR estimation all benefit.

## 4. Correlation repair (illustrative desk marks)

Five index correlations marked pair by pair (S&P 500, Euro Stoxx 50, Nikkei, Hang Seng, MSCI EM) look reasonable one by one. Together they are impossible: the smallest eigenvalue is −0.22, so a Cholesky decomposition fails and some basket would have negative variance. Higham's method finds the nearest valid matrix (Frobenius distance 0.257, against 0.273 for clipping eigenvalues and rescaling); the largest single change is 0.10, on the S&P-MSCI EM pair, marked at 0.70 and repaired to 0.60.

## What a trader takes away

- Never simulate Heston with plain Euler on index parameters. QE gives weekly steps the accuracy that Euler only reaches with daily steps.
- Longstaff-Schwartz is a lower bound: report it with its dual upper bound, or the error is unknown.
- For tails, importance sampling is worth the effort: up to a hundred times fewer paths.
- Pairwise marks do not make a correlation matrix. Repair the matrix before any multi-asset pricing.
