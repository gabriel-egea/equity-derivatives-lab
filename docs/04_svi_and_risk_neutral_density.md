# 04. SVI fit and the risk-neutral density of the S&P 500

Roadmap: Part 7 (volatility surface construction). Code: `src/edlab/vol/svi.py`. Tests: `tests/test_svi.py`. Experiment: `experiments/e04_spx_svi.py`.

## Questions

1. How well does SVI, the parameterization used by many desks, fit a real SPX smile?
2. Is the fitted smile free of butterfly arbitrage?
3. What probabilities does the option market assign to large moves of the S&P 500, compared with a lognormal model?

## Method

Raw SVI writes the total implied variance w = σ²T as a function of log-moneyness k = ln(K/F):

    w(k) = a + b · [ρ(k − m) + √((k − m)² + σ²)]

Five parameters: a sets the level, b the angle between the wings, ρ the asymmetry, m the horizontal position, σ the curvature at the bottom. Far from the money, w is linear in k with slopes b(1 − ρ) on the left and b(1 + ρ) on the right. Roger Lee's moment formula requires both slopes to be at most 2.

**Fitting.** Least squares on total variance, each quote weighted by the inverse squared bid-ask width (converted from vol to variance), with bounds on all five parameters and 48 starting points.

**Butterfly arbitrage.** A smile is free of butterfly arbitrage when the implied density is positive, which is Durrleman's condition:

    g(k) = (1 − k·w′ / 2w)² − (w′² / 4)·(1/w + 1/4) + w″ / 2 ≥ 0

**Density.** The risk-neutral density in k is g(k) / √(2πw) · exp(−d₂² / 2). This is Breeden-Litzenberger, the second derivative of call prices in strike, written in closed form for SVI.

## Validation

| Test | Result |
|---|---|
| Exact SVI prices | all five parameters recovered to 1e−5 |
| 0.1 vol point noise | fitted smile within 0.2 vol points everywhere |
| First and second derivatives | match finite differences to 1e−6 |
| SVI density vs numerical ∂²C/∂K² | equal to 1e−4 |
| Density integral | 1.0000 |
| Known arbitrageable SVI (Vogt's example in Gatheral-Jacquier) | g < 0 detected; a clean SVI gives g > 0 |
| Mutation: sign error in Durrleman's formula | 2 tests fail |

## Real data: SPX, 14 December 2026, expiry 19 March 2027

![SVI fit and density](../results/e04_spx_svi.png)

### Finding 1: SVI fits the core of the smile, not the far wings

| Strikes (% of forward) | Quotes | RMSE (vol pts) | Fitted vol inside bid-ask | Butterfly arbitrage |
|---|---|---|---|---|
| 90% to 107% | 149 | 0.03 | 99% | none |
| 80% to 110% | 194 | 0.05 | 80% | yes, outside the data |
| 70% to 115% | 231 | 0.13 | 38% | none |
| 50% to 130% | 261 | 0.33 | 22% | none |

The data are not the problem: each quote deviates from the interpolation between its two neighbours by less than 0.1 vol point. Five parameters cannot follow the far left wing of a three-month SPX smile and its core at the same time. The 80% to 110% fit is a warning: inside the data it is excellent, but it creates a butterfly arbitrage just outside, which a desk using it for extrapolation would quote to the market. This is why desks use extensions (SVI jump-wings, SSVI across maturities) or constrained splines, and always check arbitrage on the whole strike axis, not only where quotes exist.

**Correction (doc 12).** The arbitrage check above used log-moneyness from −1.2 to 0.5, that is up to 1.65 times the forward. Checked on a wider axis, the 50% to 130% fit has Durrleman g < 0 between 2.0 and 4.5 times the forward, and its call prices increase with strike above 125% of the forward. The downside probabilities below use the density at low strikes only and are unaffected; the right wing of this fit must not be used for extrapolation.

The first version of the fitter solved the three linear parameters exactly and optimized the other two. It degenerated: the optimizer pushed m outside the data and σ to 1e−5, turning the smile into a straight line with b = 433 million. Bounding every parameter and fitting all five together fixed it.

### Finding 2: the market prices crashes far above a lognormal

From the arbitrage-free 50% to 130% fit:

| Event by 19 March 2027 | SVI (market) | Lognormal at ATM vol (19.5%) | Ratio |
|---|---|---|---|
| S&P below 70% of forward (4,950) | 2.2% | 0.02% | 110 |
| below 80% (5,660) | 5.1% | 1.4% | 3.7 |
| below 90% (6,370) | 13.5% | 15.6% | 0.9 |
| above 110% (7,780) | 12.8% | 15.7% | 0.8 |
| above 120% (8,490) | 0.4% | 3.0% | 0.1 |

The density has a heavy left tail, a peak above the forward and a thin right tail. Under the risk-neutral measure the market expects the index most likely to drift up a little, with small odds of a large rally and much larger odds of a crash than a lognormal allows.

These are risk-neutral probabilities: they include the premium investors pay for crash protection, so they overstate the real-world frequency of crashes. That gap is the variance risk premium, measured in Part 8.

## What a trader takes away

- A five-parameter smile is excellent in the core and unreliable in the far wings. Always report the fit by strike range, not one global error.
- Check arbitrage on the whole axis. A fit that is perfect where quotes exist can still be arbitrageable where you extrapolate.
- The skew is the market price of crash risk: about 5% risk-neutral odds of a 20% fall in three months, almost four times the lognormal answer.
