# 26. Expert numerics: American PDE solvers, Heston ADI, Broadie-Kaya, AAD, fractional FFT

The pricing engines of docs 5, 12, 13 and 15 work. This doc adds the methods a production library uses when "works" is not enough: exact projection for American options, two-dimensional PDEs for stochastic volatility, exact simulation of Heston, adjoint differentiation for hundreds of Greeks at once, and Fourier pricing on an arbitrary strike grid. Each is measured on real SPX and SPY inputs.

Code: `src/edlab/methods/pde.py` (`brennan_schwartz`, `ikonen_toivanen`), `heston_adi.py`, `broadie_kaya.py`, `aad.py`, `frft` and `carr_madan_frft` in `fourier.py`. Experiment: `experiments/e26_expert_numerics.py`; results in `results/e26_expert_numerics.json`. Heston parameters are the joint SPX calibration of doc 16 (κ = 4.27, θ = 0.060, ξ = 1.44, ρ = −0.77, v₀ = 0.053; Feller ratio 0.25).

## 1. American options: four ways to solve the same linear complementarity problem

Each Crank-Nicolson step of an American option is a linear complementarity problem: A·V ≥ b, V ≥ payoff, with equality in one of the two at every node.

- **Penalty** (doc 12): add a large penalty where V < payoff and iterate the active set.
- **PSOR**: projected successive over-relaxation, the textbook method, one projection per node per sweep.
- **Brennan-Schwartz**: when the exercise region is a single interval (puts: low spots), a tridiagonal elimination run toward the free boundary followed by a substitution with projection solves the LCP exactly, in one pass.
- **Ikonen-Toivanen**: operator splitting. Solve the unconstrained system with a Lagrange multiplier λ from the previous step, then project and update λ. One linear solve per step, no iteration, first-order splitting error.

One-year SPY put struck at 730 on 18 December 2026 (spot 727.39, 18% vol, 4.5% rate, four quarterly dividends of about $2). Reference from Brennan-Schwartz on a 3,200 × 1,600 grid: $43.280, of which $2.132 is early-exercise premium. Error against the reference and time:

| Grid (space × time) | Penalty | Brennan-Schwartz | Ikonen-Toivanen | PSOR |
|---|---|---|---|---|
| 100 × 50 | 6.55¢, 9 ms | 6.55¢, 9 ms | 6.74¢, 5 ms | 6.55¢, 94 ms |
| 200 × 100 | 1.95¢, 15 ms | 1.95¢, 30 ms | 2.07¢, 10 ms | 1.95¢, 452 ms |
| 400 × 200 | 0.41¢, 33 ms | 0.41¢, 150 ms | 0.46¢, 17 ms | 0.41¢, 2,730 ms |
| 800 × 400 | 0.44¢, 96 ms | 0.44¢, 433 ms | 0.47¢, 44 ms | |

Penalty, Brennan-Schwartz and PSOR give the same price to within 10⁻⁷: they solve the same discrete problem exactly. Ikonen-Toivanen pays 0.05 to 0.2 cents of splitting error and is twice as fast as the next method; for a market maker repricing thousands of American options it is the method of choice. PSOR is 80 times slower than penalty at 400 nodes, because its convergence rate degrades as the grid is refined; it should be retired. Brennan-Schwartz in pure Python loses to the vectorized penalty, but in C it costs one tridiagonal solve, the cheapest exact method there is. Beyond 400 × 200 the error stops falling at 0.4 cents: the dividend jumps are interpolated across a grid that does not move with them, which dominates.

## 2. Heston with ADI: a two-dimensional PDE in a fraction of a second

The Heston PDE has a mixed derivative ρξvS·∂²V/∂S∂v, which forbids a simple alternating-direction split. Following In 't Hout and Foulon (2010), the operator is split into A₀ (mixed term, always explicit), A₁ (S-direction) and A₂ (v-direction, implicit), on non-uniform grids concentrated around the strike and near v = 0. Four schemes:

- **Douglas**: explicit predictor, one implicit correction per direction. Second order only when θ = ½ and there is no mixed term.
- **Craig-Sneyd (CS)**: adds a correction of the mixed term.
- **Modified Craig-Sneyd (MCS)** with θ = ⅓ and **Hundsdorfer-Verwer (HV)** with θ = ½ + √3/6: second order and stable with the mixed term.

Two damping half-steps of implicit Euler smooth the payoff kink first. Maximum error on the 90%, 100% and 110% calls against COS (N = 4,096), with the doc 16 parameters:

| Expiry | Grid (S × v × time) | Douglas | CS | MCS | HV | Time (3 strikes) |
|---|---|---|---|---|---|---|
| 19 Mar 2027 | 100 × 50 × 50 | $2.23 | $1.45 | $1.43 | $1.54 | 0.2 s |
| 19 Mar 2027 | 200 × 100 × 100 | $0.92 | $0.47 | $0.45 | $0.49 | 1.1 s |
| 17 Dec 2027 | 100 × 50 × 50 | $0.96 | $0.44 | $0.43 | $0.46 | 0.2 s |
| 17 Dec 2027 | 200 × 100 × 100 | $0.32 | $0.10 | $0.10 | $0.11 | 1.1 s |

On the one-year ATM call ($750) the second-order schemes reach a relative error of 1.3 × 10⁻⁴ on a 200 × 100 grid, and the error falls by about four each time the grid doubles. Douglas lags by a factor of three because it treats the mixed derivative only to first order. Three months out, the same grids are four to five times less accurate in dollars and 100 times less in relative terms: the solution is concentrated in a narrower region than the grid assumes. A production grid would scale its concentration with √T.

The PDE gives the Greeks of a full grid of spots and variances at no extra cost. For the one-year ATM call: delta 0.746, gamma 2.1 × 10⁻⁴ per point, and ∂V/∂v = 1,120, that is $5.1 per vol point at the current 22.9% (∂V/∂σ = 2σ·∂V/∂v, divided by 100). COS gives one price per strike; ADI gives the whole surface, which is why it prices barriers and Americans under Heston where Fourier methods cannot.

## 3. Broadie-Kaya exact simulation vs discretization

Euler schemes for Heston are biased because the variance is truncated at zero, which matters when the Feller condition fails (here 2κθ/ξ² = 0.25). Broadie and Kaya (2006) simulate exactly: draw v_T from its scaled non-central chi-square law, then draw ∫v dt conditional on v₀ and v_T by inverting its characteristic function numerically (a ratio of modified Bessel functions of complex argument), and finally draw log S_T from a normal whose mean and variance depend on both.

Two implementation details decide whether it works:

- The Bessel function I_ν of non-integer order (here ν = −0.75) has a branch cut on the negative real axis, and its complex argument winds around the origin as the frequency grows. Tracking the winding number and multiplying by e^(2πiνm) is necessary; without it the test prices are wrong by many standard errors.
- The Fourier inversion is truncated at u_ε = width × conditional mean. With a width of 12 (a common choice for low vol of vol) the conditional law of ∫v, which reaches 8.5 times its mean in the 0.1% tail when ξ = 1.44, is cut off: integrated variance is biased 1.3% low, and the put and ATM call come out 2.7 to 3.8 standard errors low. A width of 30 with 500 terms removes the bias.

One-year SPX options (spot 6,988.5): bias in dollars and in standard errors, against COS.

| Scheme | Paths | Seconds | 80% put | 100% call | 110% call |
|---|---|---|---|---|---|
| Broadie-Kaya, exact | 40,000 | 28.9 | −3.6 (−1.4 se) | −4.8 (−1.0 se) | +3.2 (+1.2 se) |
| Euler, 12 steps | 200,000 | 0.09 | +15.6 (+12 se) | +31.7 (+15 se) | +37.6 (+27 se) |
| Euler, 52 steps | 200,000 | 0.40 | +4.0 (+3 se) | +6.8 (+3 se) | +8.0 (+6 se) |
| Euler, 252 steps | 200,000 | 2.0 | +1.5 (+1 se) | +2.1 (+1 se) | +1.3 (+1 se) |
| Andersen QE, 4 steps | 200,000 | 0.05 | +9.5 (+8 se) | +19.7 (+9 se) | +23.9 (+20 se) |
| Andersen QE, 12 steps | 200,000 | 0.15 | −1.3 (−1 se) | −0.9 (−0.4 se) | +4.9 (+4 se) |

Reference prices: $154.0, $440.5 and $364.3. Broadie-Kaya is unbiased but about 1,000 times slower per path than Andersen's quadratic-exponential scheme, which reaches the same accuracy with 12 monthly steps. That is why QE, and not the exact scheme, is the industry standard; Broadie-Kaya remains the benchmark to test it against, and the right tool for a single long step (a European on a variance-dependent payoff) where QE would need many.

## 4. Adjoint algorithmic differentiation

`aad.py` implements reverse-mode differentiation with a tape: each operation records its inputs and the local derivative, and one backward sweep propagates the sensitivity of the output to every input. The cost of all first-order Greeks is a constant multiple of one pricing, whatever their number.

On closed-form Black-Scholes, the five tape Greeks (delta, vega, rho, dividend rho, theta) match the analytic formulas to 10⁻¹⁰.

On a Monte Carlo problem with real inputs: a one-year SPX arithmetic Asian call (monthly fixings, strike at spot 6,988.5), with a term structure of 12 monthly forward vols read from the SVI fits of the four chains (20.0%, 19.3%, 19.2%, then 19.6%), 100,000 paths, 252 daily steps:

| Quantity | Value |
|---|---|
| Price | $385.63 |
| Delta / rho / dividend rho | 0.563 / 1,791 / −2,177 |
| Vega by month, per vol point | 3.6, 2.9, 2.5, 2.0, 1.6, 1.2, 0.9, 0.6, 0.4, 0.2, 0.1, 0.0 |
| Total vega, per vol point | 16.2 |
| Max relative difference AAD vs central bumps (same paths) | 2 × 10⁻⁴ |
| Time: one price / AAD (15 Greeks) / bumps (12 vegas) | 0.52 s / 1.26 s / 14.2 s |

AAD delivers 15 Greeks for 2.4 times the cost of one price; bumping the 12 vegas alone takes 27 prices. With a full local vol grid of 500 nodes, the ratio would be 2.4 against 1,000. The bucketed vega profile is itself informative: an Asian option has almost no exposure to the last months, since each late fixing weighs only 1/12 of the average.

AAD needs pathwise-differentiable payoffs. A digital or a barrier must be smoothed first, which is the trade-off every bank's AAD implementation documents.

## 5. Fractional FFT

Carr-Madan with the standard FFT ties the strike spacing λ to the frequency spacing η through λη = 2π/N. With N = 4,096 and η = 0.25, the log-strike spacing is 0.006 and most of the 4,096 strikes are useless (from 0.0001% to 10⁶ times the forward). The fractional FFT (Bailey-Swarztrauber, used for options by Chourdakis 2004) computes the sums Σ x_j e^(−2πiajk) for any a with three FFTs of size 2N (Bluestein's chirp-z trick), so the strike grid can cover exactly the quoted range.

Pricing the 152 quoted strikes of the December 2027 SPX slice under Heston (reference: COS with N = 8,192):

| Method | Max error | Time per slice |
|---|---|---|
| COS, N = 256 | $0.002 | 1.4 ms |
| FFT, N = 4,096 | $0.094 | 3.2 ms |
| FFT, N = 256 | $22.60 | 0.3 ms |
| FRFT, N = 256, strikes 55% to 135% | $0.030 | 0.4 ms |
| FRFT, N = 128 | $0.401 | 0.3 ms |

With 256 points the fractional FFT is 750 times more accurate than the standard FFT at the same cost, and three times more accurate than a standard FFT 16 times larger. COS remains the most accurate per millisecond for a slice of 150 strikes; FRFT wins when a model needs prices on a dense strike grid (a density, a local vol extraction) within a known range.

## What a trader takes away

- For American options, use Ikonen-Toivanen or penalty; never PSOR in a production loop.
- Heston ADI with MCS or HV prices at the money to 10⁻⁴ in a second and gives the whole Greek surface; it is the route to American and barrier options under stochastic vol.
- Exact Heston simulation is a benchmark. Monthly QE steps price as well for 1/200 of the cost.
- AAD makes the number of Greeks irrelevant to the cost of risk. Bucketed vegas of a Monte Carlo book become as cheap as its price.
- Match the Fourier grid to the strikes you need: a fractional FFT of 256 points beats a standard FFT of 4,096.
