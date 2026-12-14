# 13. Fourier methods and the models they unlock: Heston, Bates, Merton, VG, NIG, CGMY on the SPX smile

Roadmap: Part 5 (and the one-expiry part of Part 9). Code: `src/edlab/methods/fourier.py`. Tests: `tests/test_fourier.py`. Experiment: `experiments/e13_fourier_models.py`.

## Questions

1. How accurate and how fast are COS, Carr-Madan FFT and the Lewis integral?
2. Which model reproduces the SPX March 2027 smile best when calibrated on one expiry?
3. What do the fitted parameters say, and can they be trusted?

## Method

Every model enters through the characteristic function of x = ln(S_T/F), built so that E[eˣ] = 1:

| Model | Parameters | Characteristic exponent |
|---|---|---|
| Black-Scholes | σ | −½σ²u² |
| Merton jump-diffusion | σ, λ, μ_J, σ_J | adds λ(e^{iuμ_J − ½σ_J²u²} − 1) |
| Variance Gamma | σ, ν, θ | −ln(1 − iuθν + ½σ²νu²)/ν |
| NIG | α, β, δ | −δ(√(α² − (β + iu)²) − √(α² − β²)) |
| CGMY | C, G, M, Y | CΓ(−Y)[(M − iu)^Y − M^Y + (G + iu)^Y − G^Y] |
| Heston | κ, θ, ξ, ρ, v₀ | closed form in the "little trap" formulation (Albrecher et al.) |
| Bates | Heston + λ, μ_J, σ_J | Heston × Merton jumps |

The Lévy models get their martingale correction automatically from ψ(−i). Three pricers sit on top:

- **COS** (Fang-Oosterlee 2008): cosine expansion of the density on [a, b], with the range set from numerical cumulants. Puts are priced directly and calls come from parity, which is the stable choice.
- **Carr-Madan FFT** with damping α = 1.5, Simpson weights and 4,096 points: a whole log-strike grid in one FFT.
- **Lewis (2001)**: one real integral per strike, by adaptive quadrature. It serves as the reference.

## Validation

| Test | Result |
|---|---|
| Black-Scholes through each pricer | COS and Lewis to 10⁻⁹, FFT to 10⁻³ |
| E[e⁰ˣ] = 1 and E[eˣ] = 1 for all seven models | to 10⁻¹⁰ |
| Heston benchmark of the COS paper (5.785155450) | COS and Lewis to 10⁻⁶, FFT to 10⁻⁴ |
| Variance Gamma benchmark (10.993703187, T = 0.1) | Lewis to 10⁻⁶, COS to 5·10⁻⁵ (the short-maturity VG density is singular, so COS converges slowly) |
| CGMY benchmark (19.812948843) | COS to 10⁻⁶ |
| Merton vs the Poisson series of Black prices | 10⁻⁸ |
| Heston with almost no vol of vol | Black at the integrated variance |
| Bates: put-call parity, COS vs Lewis vs FFT | 10⁻¹⁰, 10⁻⁶, 2·10⁻³ |
| Negative ρ | put skew |
| Mutations (COS first-term weight, Heston g, Simpson weight, martingale correction) | each detected |

A numerical trap appeared on the way: with a vol of vol of 10⁻³, the fourth cumulant estimated by finite differences came out at 160 instead of almost 0, and the COS range collapsed. Cumulants are now estimated with wider steps and the fourth-order term is capped. Generic numerical methods need guard rails at parameter extremes.

## Speed and accuracy on a 300-strike SPX strip (Heston)

| Method | Time for 300 strikes | Max error vs Lewis (index points) |
|---|---|---|
| COS, N = 32 | | 27 |
| COS, N = 64 | | 3.9 |
| COS, N = 128 | 1.3 ms | 0.15 |
| COS, N = 256 | | 0.0035 |
| COS, N = 512 | 6.1 ms | |
| FFT, 4,096 points | 1.4 ms | 0.29 (interpolation between log-strikes 0.6% apart) |
| Lewis integral | 4.7 s | reference |

COS with N = 256 to 512 prices the whole strip to a thousandth of an index point in a few milliseconds, more than 700 times faster than one-integral-per-strike. That speed is what makes calibration loops possible.

## Calibration to the SPX March 2027 smile (243 OTM quotes, 60% to 115% of the forward)

Each model minimizes vega-scaled price errors weighted by the bid-ask width, from six starting points, with COS inside the loop.

![Calibrations](../results/e13_fourier_models.png)

| Model | Parameters | RMSE (vol pts) | Core 95-105% | Left wing below 85% | Max error | Inside bid-ask |
|---|---|---|---|---|---|---|
| **Bates** | 8 | **0.16** | 0.09 | 0.35 | 0.96 | **40%** |
| CGMY | 4 | 0.26 | 0.12 | 0.57 | 1.46 | 27% |
| NIG | 3 | 0.56 | 0.16 | 1.31 | 3.20 | 17% |
| Heston | 5 | 0.56 | 0.16 | 1.32 | 3.24 | 16% |
| Variance Gamma | 3 | 1.22 | 0.37 | 2.86 | 6.24 | 7% |
| Merton | 4 | 1.40 | 0.57 | 3.24 | 7.50 | 5% |
| (SVI, doc 04) | 5 | 0.33 | | | 2.19 | 22% |

Three findings:

1. **The left wing decides the ranking.** Every model fits the core to within 0.1 to 0.6 vol point. They differ on puts below 85% of the forward, where SPX skew is steepest. Bates combines stochastic volatility for the core with jumps for the wing and beats the five-parameter SVI curve, using economically interpretable parameters.
2. **Heston on one expiry degenerates.** κ hits its upper bound of 20 with a vol of vol of 3.3 and v₀ = 0.19 (an instantaneous vol of 43%) mean-reverting to θ = 0.026 within weeks. With one maturity, κ, θ and v₀ cannot be told apart: only their combination over three months matters. A three-parameter NIG fits as well as Heston here. A meaningful Heston calibration needs several expiries (Part 9).
3. **The jumps the market prices.** Bates puts about 3.9 jumps a year of −3.7% on average (σ_J = 4.9%); CGMY finds Y = 1.09 (infinite activity, infinite variation) and G = 1.8 ≪ M = 50, a down tail much fatter than the up tail. Both say the same thing as doc 04: downside crashes are priced far above a diffusion.

## What a trader takes away

- COS is the workhorse: milliseconds for a full strip with controlled error. FFT is equally fast but tied to its grid. Lewis is the slow reference.
- For one index expiry, a jump model is needed to reach the put wing.
- Calibrated parameters on a single slice are not identified: read combinations, never individual values, and never calibrate a dynamic model on one expiry and then trade its dynamics.
