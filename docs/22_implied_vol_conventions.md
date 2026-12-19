# 22. Implied volatility in three iterations, de-americanization, strike and delta conventions

Roadmap: Part 6 (remaining items). Code: `src/edlab/vol/rational.py`, `src/edlab/vol/conventions.py`; a robustness fix in `src/edlab/methods/american.py`. Tests: `tests/test_iv_conventions.py`. Experiment: `experiments/e22_iv_conventions.py`.

## Questions

1. Can implied vol be inverted to machine precision in two or three iterations everywhere, as Jäckel's "Let's Be Rational" does?
2. How wrong is an implied vol read from an American option with a European formula, and how is it fixed?
3. What do "ATM" and "25 delta" mean, and how much do the conventions move the strike on the SPX?

## Method

**Solver.** Everything is reduced to an out-of-the-money normalized call b(x, s) = e^{x/2}Φ(x/s + s/2) − e^{−x/2}Φ(x/s − s/2), with x = ln(F/K) ≤ 0 and s = σ√T, using the put-call symmetry p(x, s) = c(−x, s). b is computed with the scaled complementary error function so that prices as small as 10⁻³⁰⁰ keep full relative precision. As in Jäckel's method, the domain splits at the inflection point s_c = √(2|x|):

- below b(s_c), the objective is ln b − ln β, which is nearly linear in s in the wing;
- near the upper bound e^{x/2}, the objective is ln(e^{x/2} − b);
- in between, b − β itself.

Each mode uses third-order Householder steps with exact first, second and third derivatives (b″/b′ = x²/s³ − s/4), inside a bracket kept by bisection as a safeguard. Jäckel's rational initial guesses are replaced by a few bisection steps, so this is a simpler cousin of his method, measured below.

**De-americanization.** Invert the American price for its volatility with the ALO integral method of doc 21, then reprice the European option at that volatility.

**Conventions.** Log-moneyness and standardized moneyness k/(σ√T); spot, forward and premium-adjusted deltas (the premium-adjusted forward call delta is (K/F)N(d₂)); strikes from deltas on a smile, with the right branch chosen for the non-monotonic premium-adjusted call delta; ATM spot, ATM forward, delta-neutral straddle K = F e^{σ²T/2} and its premium-adjusted version K = F e^{−σ²T/2}, solved as fixed points on the smile.

## Validation

| Test | Result |
|---|---|
| 3,000 random normalized cases, x ∈ [−6, 0], s ∈ [0.005, 5] | relative error below 10⁻¹², 95% within 3 iterations |
| Prices to vols, calls and puts, strikes 50 to 200, vols 5% to 80% | 10⁻¹⁰ |
| Normalized call vs Black-76, in and out of the money | 10⁻¹² |
| Spot, forward and premium-adjusted deltas | match analytic Greeks and the identity Δ_pa = Δ − C/(DF·F) |
| Strike from delta, four conventions, calls and puts, on a skewed smile | round trip to 10⁻¹⁰ |
| Delta-neutral straddle | call delta + put delta = 0 to 10⁻¹⁰ |
| De-americanization | recovers the vol to 10⁻⁶; a naive European inversion is biased up |
| Mutations (Householder curvature terms, ITM normalized call, premium-adjusted delta, DNS sign, de-americanized price) | each detected after two tests were added |

A safeguard was also added to ALO: below about 2% vol its FP-B form can divide by zero, so it now falls back to FP-A and never returns a value under the intrinsic value.

## 1. Solver benchmark (20,000 random options, log-moneyness from −6 to 6, total vol from 0.005 to 5)

| Solver | Failures | Median iterations | Within 3 iterations | Maximum | Time per call |
|---|---|---|---|---|---|
| **Rational Householder (this doc)** | 0 | **3** | **99.7%** | 12 | **20 µs** |
| Newton in a bracket (doc 03) | 0 | 7 | 0.05% | 16 | 747 µs |

Both solvers reach the same maximum error, 7·10⁻⁷, on deep in-the-money options where the time value is 10⁻¹⁰ of the price: the price itself does not contain more digits of volatility, so no method can do better. The new solver is 37 times faster in pure Python, which matters when a surface of 10⁵ quotes is inverted every second.

## 2. De-americanization (SPY-style puts, March 2027, SOFR 3.91%, dividend yield 1.2%, vols from the SPX SVI)

| Strike / spot | True vol | American put | European formula on the American price | Bias | After de-americanization |
|---|---|---|---|---|---|
| 80% | 33.28% | 4.29 | 33.32% | +0.04 pt | exact |
| 90% | 26.31% | 10.06 | 26.39% | +0.08 | exact |
| 100% | 19.90% | 26.26 | 20.18% | +0.28 | exact |
| 105% | 17.15% | 43.70 | 17.94% | +0.79 | exact |
| 110% | 14.99% | 70.83 | 18.19% | **+3.20** | exact |
| 120% | 13.93% | 140.52 (= intrinsic) | 28.75% | +14.8 | undefined |

Reading American quotes with Black-Scholes turns the early-exercise premium into fake volatility. The error is small out of the money and explodes in the money: on a 110% put, it adds 3.2 vol points. A put trading at intrinsic carries no volatility information. Calls are unaffected here (bias below 10⁻¹⁰) because with q < r they are never exercised early. Practitioners avoid the problem by building single-stock and ETF surfaces from out-of-the-money options only, then de-americanizing what remains.

## 3. Conventions on the SPX March 2027 slice (spot 6,988.5, forward 7,076.1)

| ATM definition | Strike | Vol |
|---|---|---|
| ATM spot | 6,988.5 | 20.22% |
| ATM forward | 7,076.1 | 19.49% |
| Delta-neutral straddle | 7,110.1 | 19.21% |
| Delta-neutral straddle, premium-adjusted | 7,040.1 | 19.78% |

| 25-delta convention | Put strike | Call strike | Risk reversal |
|---|---|---|---|
| Spot delta | 6,563.6 | 7,508.9 | −7.78 vol pts |
| Forward delta | 6,563.6 | 7,508.9 | −7.78 |
| Premium-adjusted spot | 6,506.3 | 7,487.9 | −8.18 |
| Premium-adjusted forward | 6,506.3 | 7,487.9 | −8.18 |

"ATM" spans 121 index points and 1 vol point depending on the definition, because the SPX skew is steep. Spot and forward deltas barely differ at three months on an index with low carry. Premium adjustment, standard in FX and absent in equity index markets, would shift the 25-delta put by 57 points and the risk reversal by 0.4 points. A trader quoting "25-delta risk reversal" must say which delta.

## What a trader takes away

- A good implied vol solver takes three iterations. A slow one is a bottleneck in every surface pipeline.
- Never read implied vol from an in-the-money American option with Black-Scholes.
- ATM and 25-delta are conventions, not facts. Always state which one is used.
