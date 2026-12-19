# 24. Local vol from an arbitrage-free surface, Andreasen-Huge, SABR as a model, normal SABR, Kou jumps

Doc 18 built local vol from SSVI, which is arbitrage-free but misprices the one-month smile by 2.5 vol points. This doc builds local vol from the per-slice arbitrage-free SVI fits of doc 23, then calibrates local vol directly to quotes with the Andreasen-Huge method. It then separates SABR the formula from SABR the model, fits SABR in normal vols, confronts SABR's dynamics with 20 years of VIX moves, and calibrates the Kou double-exponential jump model.

Data: SPX chains of 14 December 2026 (spot 6,988.5), VIX and SPX daily closes since 2004. Code: `src/edlab/models/localvol.py`, `src/edlab/vol/sabr.py` (normal SABR, Monte Carlo, Bartlett delta), `cf_kou` in `src/edlab/methods/fourier.py`. Experiment: `experiments/e24_local_vol_sabr_kou.py`; results in `results/e24_local_vol_sabr_kou.json` and `results/e24_local_vol.png`.

## 1. Dupire local vol from the arbitrage-free SVI surface

`SliceSurface` interpolates the four constrained SVI slices linearly in total variance at fixed log-moneyness, so ∂w/∂T is piecewise constant in time and positive at every strike. Gatheral's formula then gives local vol with analytic k-derivatives.

| Expiry | SVI surface RMSE | Local vol, Dupire PDE | Local vol, Monte Carlo (100k paths) | PDE vs SVI, max gap |
|---|---|---|---|---|
| 15 Jan 2027 | 0.81 | 0.81 | 1.05 | 0.05 |
| 19 Mar 2027 | 0.37 | 0.39 | 0.39 | 0.30 |
| 17 Jun 2027 | 0.27 | 0.30 | 0.26 | 0.24 |
| 17 Dec 2027 | 0.11 | 0.16 | 0.14 | 0.18 |

RMSE in vol points against the market mids. The forward Dupire PDE reprices all four expiries in 0.18 seconds and stays within 0.3 vol points of the surface it was built from; the gap is the price of finite differences on a sinh grid. The Monte Carlo run takes 4 seconds for 100,000 paths and 505 steps, and is noisier at one month where local vol reaches 140% at k = −0.4 (figure).

The local vol skew at half the maturity is 1.9 to 2.3 times the implied ATM skew at that maturity (−1.66 vs −0.86 at one month, −0.70 vs −0.32 at one year). This is the "local vol skew is twice the implied skew" rule of thumb, found here on real data. It is why local vol produces forward smiles that are too flat: the skew is spent on today's smile through the spot dependence, and none is left for tomorrow's.

Local vol is piecewise constant in time between listed expiries, which shows as horizontal bands in the heat map. A desk would smooth ∂w/∂T with a variance clock (doc 23) before pricing path-dependent exotics, since the bands would otherwise leave visible kinks in the barrier prices on either side of each listed expiry.

## 2. Andreasen-Huge: one implicit step per expiry

Andreasen and Huge (2011) skip the fitted surface altogether. Between two listed expiries, they take a single fully implicit step of the forward equation ∂c/∂T = ½σ²(x)x²∂²c/∂x² (c is the call price normalized by forward and discount factor, x = K/F) and calibrate the piecewise-linear σ(x) on 13 nodes so that the resulting prices match the quotes.

| Expiry | RMSE | Max error | Inside bid-ask |
|---|---|---|---|
| 15 Jan 2027 | 0.058 | 0.25 | 99.5% |
| 19 Mar 2027 | 0.021 | 0.16 | 100% |
| 17 Jun 2027 | 0.017 | 0.07 | 100% |
| 17 Dec 2027 | 0.011 | 0.03 | 100% |

The four expiries calibrate in 0.08 seconds in total. Every price grid is decreasing and convex in strike by construction: an implicit step of a diffusion equation with positive coefficients preserves both properties (an M-matrix argument), so the output is arbitrage-free without any constraint in the optimizer. This is 7 to 11 times more accurate than the best parametric fit of doc 23 on each slice, and about 60 times faster than one constrained SVI fit.

The price of this accuracy is the interpolation. Between expiries, Andreasen-Huge prices by one implicit step of the partial time interval with the next expiry's σ(x). On 19 February 2027 this gives an ATM vol of 20.07%, against 19.60% from linear total variance interpolation of SVI (doc 23). Both are arbitrage-free; they disagree by half a vol point because they are different models of how variance accrues between expiries. A desk using Andreasen-Huge quotes the unlisted expiry from its own model and must state it.

## 3. SABR the formula vs SABR the model

Doc 23 fitted lognormal SABR (β = 1) to each slice with the Obloj formula. The formula is an expansion that is accurate when ν²T is small; here ν²T is 0.63 to 0.74 on every slice. Simulating the SABR dynamics with the fitted parameters (200,000 paths, up to 800 steps) and re-reading the implied vols:

| Expiry | ν²T | Formula RMSE vs market | SABR Monte Carlo RMSE vs market | Max formula − MC | Where | ATM formula − MC |
|---|---|---|---|---|---|---|
| 15 Jan 2027 | 0.63 | 0.41 | 0.71 | 1.36 | 5,300 | 0.00 |
| 19 Mar 2027 | 0.69 | 0.13 | 0.29 | 0.78 | 5,350 | −0.01 |
| 17 Jun 2027 | 0.73 | 0.18 | 0.29 | 0.73 | 5,375 | −0.04 |
| 17 Dec 2027 | 0.68 | 0.08 | 0.29 | 0.56 | 5,475 | 0.08 |

Strikes between 0.75 and 1.15 times the forward. At the money, formula and model agree to 0.08 points. In the deep put wing they differ by 0.6 to 1.4 points: the SABR process with these parameters does not produce the smile the formula fitted. A desk that calibrates with the formula and prices exotics by simulating SABR is pricing in a model that does not reproduce its own vanillas, by a full vol point at the 25% downside.

## 4. Normal SABR on an equity index

Normal (β = 0) SABR is the rates-market standard since negative rates. Converting the SPX smile to Bachelier vols, the ATM normal vol is 1,390 to 1,430 index points per year and the deep puts reach 3,660 points at one month. Fitting normal SABR in Bachelier space and reading the fit back in lognormal vols:

| Expiry | Normal SABR RMSE | Lognormal SABR (β=1) RMSE | ρ | ν |
|---|---|---|---|---|
| 15 Jan 2027 | 0.39 | 1.00 | −0.71 | 2.45 |
| 19 Mar 2027 | 0.24 | 0.26 | −0.70 | 1.36 |
| 17 Jun 2027 | 0.25 | 0.20 | −0.71 | 0.92 |
| 17 Dec 2027 | 0.21 | 0.08 | −0.75 | 0.53 |

On the one-month slice normal SABR fits 2.5 times better than lognormal SABR. A normal backbone has local vol rising like 1/S as spot falls, which adds skew on top of the ρ effect; the short SPX smile needs exactly that extra skew. At one year it is too much, and the lognormal version wins.

## 5. SABR dynamics against 20 years of the VIX

Beyond its smile, SABR predicts how the smile moves. With β = 1, the expected change in ATM vol per unit log-return of the forward is ρν. The empirical counterpart is the regression of daily VIX changes on SPX log-returns. Dividing both by the one-month ATM skew dσ/dk (−0.86 from the SVI fit) gives the skew-stickiness ratio R: 0 for sticky moneyness, 1 for sticky strike.

| Measure | dσ_ATM / d ln S | Ratio R |
|---|---|---|
| VIX vs SPX, daily, 2004 to 2026 | −1.30 | 1.50 |
| VIX vs SPX, last 2 years | −1.81 | 2.09 |
| SABR β=1 fitted to January (ρν) | −1.99 | 2.31 |

The market moves the ATM vol faster than sticky strike would (R > 1): when the index drops 1%, the 30-day vol rises by 1.3 points on average, while sliding down a fixed smile would only add 0.86. SABR, fitted to one day's smile, predicts R = 2.3, close to the last two years and above the 20-year average. A rough rule follows: on the SPX, short-dated delta should be computed with R between 1.5 and 2, not with sticky strike.

What it means for the hedge of the March 25-delta put (strike 6,563.6):

| Delta convention | Delta |
|---|---|
| Sticky moneyness (smile moves with the forward) | −0.150 |
| SABR with α held fixed | −0.152 |
| Sticky strike (Black delta at the quoted vol) | −0.251 |
| SABR Bartlett delta (α moves by ρν per unit return) | −0.350 |

Between the most and least aggressive conventions, the hedge ratio of the same put varies by a factor of 2.3. With R = 1.5 the delta is about −0.30, with R = 2.1 about −0.36: the Bartlett delta is the one consistent with the recent market. A put seller hedging with sticky-strike delta is under-hedged by 0.05 to 0.10 delta per put, and loses on every sell-off.

## 6. Kou double-exponential jumps

Kou's model adds to Black-Scholes compound Poisson jumps whose log-sizes are exponential upward (rate η₁, probability p) and downward (rate η₂). Its characteristic function is closed-form, so COS prices a full slice in milliseconds. Calibration on the two short expiries, against Merton's normal jumps:

| Expiry | Kou RMSE | Merton RMSE | Kou jumps per year | Kou mean down-jump | Merton jumps per year | Merton mean jump |
|---|---|---|---|---|---|---|
| 15 Jan 2027 | 2.70 | 4.38 | 3.9 | −7.5% | 1.8 | −12.1% |
| 19 Mar 2027 | 0.81 | 1.23 | 1.5 | −12.8% | 0.7 | −21.2% |

Kou's RMSE is 34 to 38% lower than Merton's, because the exponential down-jump has a fatter near tail than the normal one. Both put the up-jump probability at its lower bound: the SPX market prices crashes, never melt-ups. Both still miss the one-month smile by several points and land nowhere near the bid-ask. And the parameters disagree between expiries: 3.9 jumps of −7.5% a year from January, 1.5 jumps of −12.8% from March. A Lévy process has stationary increments, so its skew decays like 1/T; the market's decays like T^(−0.42) (doc 16). Jumps explain the short end, stochastic vol the long end, which is why Bates exists and why rough volatility (Part 9, doc 25) is the next step.

## What a trader takes away

- Build local vol from an arbitrage-free surface or directly with Andreasen-Huge. Andreasen-Huge fits to within a few hundredths of a vol point in 0.1 seconds and cannot produce an arbitrage.
- Local vol skew is about twice implied skew. That is the mechanism behind its flat forward smiles.
- The SABR formula and the SABR model disagree by a vol point in the wings once ν²T approaches 1.
- On the SPX, ATM vol moves faster than sticky strike. Hedge index puts with a Bartlett or R ≈ 1.5-2 delta.
- Jump models fit one expiry, never the term structure.
