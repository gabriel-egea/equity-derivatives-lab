# 25. Forward variance models, rough Bergomi, local-stochastic vol and the forward smile

Every model so far fits today's smile. What separates them is what they say about tomorrow's: the forward smile, the price of an option that starts in six months and expires in a year. Cliquets, forward-starting options and the vega of every autocallable depend on it, and no vanilla quote pins it down. This doc builds the three model families desks use for that job: forward variance models (two-factor Bergomi), rough volatility (rough Bergomi with the hybrid scheme) and local-stochastic volatility calibrated by the particle method. It then measures how unstable Heston's parameters are when refitted every day for 16 years.

Data: SPX chains of 14 December 2026 (spot 6,988.5); VIX9D, VIX, VIX3M and VIX6M daily since 2011. Code: `src/edlab/models/rough.py`, `lsv.py`, `heston_term.py`. Experiment: `experiments/e25_rough_bergomi_lsv.py`; results in `results/e25_rough_bergomi_lsv.json` and `results/e25_rough_bergomi_lsv.png`.

## 1. The forward variance curve

Forward variance models start from the curve ξ₀(t) of instantaneous forward variances, read from variance swaps. Pricing a variance swap on each arbitrage-free SVI slice by the Carr-Madan integral of out-of-the-money options:

| Expiry | ATM vol | Variance swap vol | Forward variance vol on the interval |
|---|---|---|---|
| 15 Jan 2027 | 20.09% | 24.26% | 24.26% |
| 19 Mar 2027 | 19.46% | 23.98% | 23.83% |
| 17 Jun 2027 | 19.46% | 24.58% | 25.20% |
| 17 Dec 2027 | 19.53% | 24.13% | 23.67% |

The variance swap trades 4 to 5 points above ATM at every maturity: it is long the whole put wing. On the same day the VIX (a 30-day variance swap) closed at 24.61, against 24.26 from our one-month slice. The forward variance curve is almost flat, which leaves all the smile dynamics to the model's vol of vol and correlation.

## 2. Rough Bergomi

Rough Bergomi (Bayer, Friz, Gatheral 2016) writes the instantaneous variance as V_t = ξ₀(t)·exp(η·√(2H)·∫(t−s)^(H−½)dW_s − ½η²t^(2H)). With H < ½ the kernel is singular, the variance path is rougher than Brownian motion, and the ATM skew decays like T^(H−½). Simulation uses the hybrid scheme of Bennedsen, Lunde and Pakkanen: the first cell of the kernel is simulated exactly as a correlated Gaussian pair, the rest by a discrete convolution computed with FFT (24,000 paths, 368 daily steps, about 1.5 seconds).

Calibrating η and ρ for each H on a grid, by Monte Carlo with frozen random numbers, against eight strikes per slice (0.85 to 1.10 forward moneyness):

| H | η | ρ | RMSE (vol pts) |
|---|---|---|---|
| 0.03 | 2.59 | −0.999 | 2.08 |
| 0.06 | 2.21 | −0.999 | 1.08 |
| **0.10** | **1.90** | **−0.999** | **0.73** |
| 0.15 | 1.73 | −0.999 | 0.92 |
| 0.25 | 1.72 | −0.999 | 1.39 |

The data pick H ≈ 0.1, the value Gatheral, Jaisson and Rosenbaum estimated from realized variance. With three parameters and a flat ξ₀, rough Bergomi fits four expiries from one month to one year at 0.73 vol points RMSE (1.06 / 0.51 / 0.26 / 0.82 per slice). The fit puts ρ at its bound of −0.999 for every H: the model needs perfect spot-vol correlation to produce the SPX skew from a forward variance curve that sits 4.5 points above ATM. This is a known limitation of rough Bergomi on index smiles, and the reason for extensions (rough Heston, mixed rough Bergomi with two η's).

## 3. Two-factor Bergomi

The two-factor Bergomi model drives the forward variance curve with two Ornstein-Uhlenbeck factors, one fast (k₁ = 8, half-life one month) and one slow (k₂ = 0.35, two years), mixed with weight θ = 0.25 and correlated 0.7. These four are fixed at typical values from the literature. Only the vol of vol ω and the spot-factor correlation ρ are fitted: ω = 4.90, ρ = −0.83, RMSE 0.99 vol points. It fits slightly worse than rough Bergomi with one parameter fewer, and its term structure of vol of vol (ω·α·e^(−kτ) mixed) is set by the fixed k₁, k₂ instead of the data.

ATM skew dσ/dk on 14 December 2026:

| Expiry | Market (SVI) | Rough Bergomi | Bergomi 2F | Heston (doc 16) |
|---|---|---|---|---|
| 15 Jan 2027 | −0.86 | −0.88 | −0.84 | −1.08 |
| 19 Mar 2027 | −0.59 | −0.61 | −0.64 | −0.73 |
| 17 Jun 2027 | −0.44 | −0.45 | −0.50 | −0.50 |
| 17 Dec 2027 | −0.32 | −0.34 | −0.38 | −0.32 |
| Power-law exponent, 1M to 1Y | **−0.41** | **−0.39** | −0.33 | −0.49 |

Rough Bergomi reproduces the skew term structure point by point, with an exponent of −0.39 against −0.41 in the market. Heston decays too fast (exponential mean reversion), two-factor Bergomi too slowly over this window. Two exponentials can mimic a power law over one decade of maturities, which is what the two-factor model was built for; the rough model gets the power law by construction with one parameter.

## 4. Local-stochastic volatility by the particle method

LSV multiplies a Heston variance by a leverage function: dS/S = L(t,S)·√V·dW. The Gyöngy projection says the model reprices every vanilla of the local vol surface if L(t,S)² = σ_LV(t,S)² / E[V_t | S_t = S]. Guyon and Henry-Labordère's particle method estimates the conditional expectation on the fly from the simulated particles themselves (Nadaraya-Watson kernel, 60 nodes), so calibration and simulation are a single Monte Carlo run. Here the stochastic part is the Heston fit of doc 16 (κ = 4.27, θ = 0.060, ξ = 1.44, ρ = −0.77) with its vol of vol scaled by a mixing fraction.

With 60,000 particles and full mixing, LSV reprices the arbitrage-free SVI surface within 0.67 vol points at one month, 0.14 at three months and 0.08 at six months. The error at one month is the price of the kernel estimate where local vol reaches 140%; more particles or a finer time grid reduce it.

## 5. The forward smile: six months into one year

Implied vol of a forward-starting option paying (S₁ᵧ/S₆ₘ − k)⁺, as a function of k, against today's six-month smile:

| Model | 85% | 90% | 95% | 100% | 105% | 110% | Skew 90-110 |
|---|---|---|---|---|---|---|---|
| Today's 6-month smile (SVI) | 26.9 | 24.3 | 21.8 | 19.5 | 17.4 | 15.7 | 8.6 |
| Local vol | 25.4 | 23.5 | 21.7 | 20.4 | 19.5 | 19.1 | **4.4** |
| LSV, mixing 0.5 | 26.2 | 23.8 | 21.5 | 19.4 | 17.6 | 16.6 | 7.3 |
| LSV, mixing 1.0 | 26.6 | 23.8 | 21.0 | 18.3 | 16.0 | 15.2 | 8.7 |
| Heston | 26.9 | 24.2 | 21.4 | 18.7 | 16.4 | 15.5 | 8.7 |
| Rough Bergomi | 25.8 | 23.1 | 20.4 | 17.8 | 15.9 | 15.2 | 7.9 |
| Bergomi 2F | 25.4 | 22.6 | 19.7 | 16.9 | 14.8 | 14.2 | 8.4 |

Vols in percent. All models reprice the same vanillas (to their calibration error), yet:

- Local vol halves the forward skew, from 8.6 to 4.4 points. Its skew lives in the spot dependence of σ(t,S), which has already been spent on today's smile; six months from now the conditional smile is much flatter. This is the classic failure of local vol for cliquets: every forward-start put spread inside the product is priced with half the skew the market will most likely show when it fixes.
- Stochastic vol models keep a forward skew close to today's (7.9 to 8.7 points), because they regenerate skew from the spot-vol correlation at every date.
- LSV interpolates between the two with the mixing fraction: 4.4 at zero (pure local vol), 7.3 at one half, 8.7 at one. The mixing fraction is the desk's real model parameter for forward-skew-sensitive products, and it cannot be calibrated from vanillas. Desks set it from cliquet or forward-start quotes when they exist, or from a view.
- The forward ATM level also differs: 20.4% under local vol, 16.9% to 18.7% under the stochastic models. Stochastic vol models put more variance in the wings of the forward distribution and less at the money.

## 6. Heston parameter stability over 16 years

A full Heston recalibration needs a daily history of option chains, which this repository does not hold (only one SPX snapshot is stored; `scripts/collect_chain.py` builds the history going forward). The variance part of Heston can still be tested on real history: Heston's expected variance over T is θ + (v₀ − θ)(1 − e^(−κT))/(κT), and the VIX family gives model-free variance swap levels at 9, 30, 91 and 182 days. Fitting (κ, θ, v₀) to those four points every day from January 2011 to December 2026 (4,010 days, median relative fit error 1.7%):

| Parameter | Median | 10th-90th percentile | Median daily change | Lag-1 autocorrelation | Half-life |
|---|---|---|---|---|---|
| κ | 4.4 | 0.05 to 26.6 | 32% | 0.65 | 1.6 days |
| √θ | 25.9% | 18.6% to 92.7% | 5.2% | 0.60 | 1.3 days |
| √v₀ | 14.5% | 9.7% to 26.4% | 8.7% | 0.92 | 8.6 days |

- κ sits at its lower bound (0.05) on 18% of days and at its upper bound (30) on 9%. When the curve is inverted (VIX9D above VIX6M, 10.7% of days), the median κ is 30: Heston can only produce an inverted curve that flattens within six months by pushing mean reversion to its limit. In contango, the median κ is 3.9.
- θ and κ are nearly unidentified: a flat curve fits equally well with any κ if θ ≈ v₀. On 14 December 2026 the VIX curve was flat (25.3 / 24.6 / 25.1 / 25.5) and the fit returned κ = 0.05 with √θ = 55%, a long-run vol twice the spot level. The chain-based calibration of doc 16 on the same day gave κ = 4.27, √θ = 24.4%.
- Only v₀ behaves like a state variable (half-life 8.6 days, in line with the VIX). κ and θ, supposed to be structural constants, change by a third and a twentieth from one day to the next.

A Heston book recalibrated daily carries hedges whose model changes every morning: vega and vanna computed with yesterday's κ do not match today's. The usual remedies are to fix κ (and often θ) and recalibrate only v₀, ξ and ρ, or to move to a forward variance model where the initial curve is an input and does not need to be explained by two parameters.

## What a trader takes away

- Rough Bergomi with H = 0.1 fits the SPX skew term structure point by point with three parameters; it pays for it with ρ at −1.
- Every model fits today's vanillas; the forward smile ranges from 4.4 to 8.7 points of skew. That range is the model risk of a cliquet.
- In LSV, the mixing fraction is the parameter that matters for forward-skew products, and vanillas say nothing about it.
- Heston's κ and θ are not constants. Freeze them or use a forward variance model.
