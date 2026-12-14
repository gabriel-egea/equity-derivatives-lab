# 12. PDE methods: Crank-Nicolson, Rannacher, American exercise, barriers, dividends, Dupire

Roadmap: Part 3. Code: `src/edlab/methods/pde.py`. Tests: `tests/test_pde.py`. Experiment: `experiments/e12_pde.py`.

## Questions

1. How do the explicit, implicit and Crank-Nicolson schemes compare in accuracy, stability and speed, against trees?
2. Why do desks add Rannacher steps?
3. What is the early-exercise premium of SPY puts at today's rates?
4. When should an American call be exercised before a dividend?
5. Can one forward PDE solve price the whole SPX smile from a local volatility?

## Method

`black_scholes_pde` solves the backward Black-Scholes PDE in the spot on a non-uniform grid (sinh stretching concentrates nodes at the strike) with a θ-scheme: explicit θ = 0, fully implicit θ = 1, Crank-Nicolson θ = ½. Each step is one tridiagonal solve (`solve_banded`). Options:

- Rannacher start: the first steps are replaced by pairs of implicit half-steps to damp the payoff kink;
- American exercise by a penalty method (Newton on the active set, vectorized) or by projected SOR;
- knock-out barriers as Dirichlet boundaries placed exactly on the barrier;
- discrete cash dividends as jump conditions V(S, t⁻) = V(S − D, t⁺), with exercise allowed just before the ex-date;
- a time- and spot-dependent volatility `vol_fn(S, t)`;
- price, delta and gamma from a cubic spline on the grid, theta from the last step.

`dupire_forward_pde` solves the forward equation ∂C/∂T = ½σ_loc²K²C_KK − (r − q)KC_K − qC in the strike: one solve gives calls for every strike at once.

## Validation

| Test | Result |
|---|---|
| Crank-Nicolson | error divided by more than 3 when the grid is doubled (order 2), below 10⁻³ at 200 × 200 |
| Implicit | error halves when time steps double (order 1 in time) |
| Delta, gamma, theta from the grid | within 10⁻⁴, 10⁻⁵ and 0.2% of closed forms, calls and puts |
| Explicit scheme | stable below the CFL limit, blows up to 10¹¹ above it |
| Rannacher | gamma error near the strike more than 10 times smaller with 10 large time steps |
| American put | within 10⁻³ of a 4,001-step Leisen-Reimer tree; penalty and PSOR agree to 10⁻⁶; value never below intrinsic |
| American call, no dividend | equals the European |
| Barriers (down-and-out call, up-and-out put and call) | within 3·10⁻³ of Reiner-Rubinstein |
| Discrete dividend | matches a 400,000-path Monte Carlo of the jump model |
| American call before a large dividend | worth more than the European |
| Dupire forward PDE, flat vol | all strikes from 70% to 140% within 2·10⁻³ of Black-Scholes |
| Forward vs backward under a local vol | agree at three strikes |
| Mutations (drift sign in the operator, dividend shift sign, Rannacher removed, early exercise removed) | each detected |

## 1. Accuracy and cost: ATM SPX March 2027 call (spot 6,988, strike 7,075, vol 19.5%, value 277.55)

| Grid = steps | CN + Rannacher error | CN error | Implicit error | Leisen-Reimer tree error | CN time | Tree time |
|---|---|---|---|---|---|---|
| 50 | −0.73 | −0.72 | −1.40 | −0.0053 | 6 ms | 0.3 ms |
| 100 | −0.13 | −0.12 | −0.46 | −0.0014 | 9 ms | 0.6 ms |
| 200 | −0.023 | −0.022 | −0.19 | −0.0003 | 21 ms | 1.2 ms |
| 800 | −0.0026 | −0.0026 | −0.045 | −0.00002 | 82 ms | 3.1 ms |

![PDE](../results/e12_pde.png)

For a European vanilla, the Leisen-Reimer tree is about a hundred times more accurate in a fifteenth of the time: it puts the strike between nodes and its parameters come from the closed form. The PDE earns its place elsewhere: American exercise with smooth Greeks, barriers, discrete dividends, local volatility, and the forward equation. At equal grid size, Crank-Nicolson is 2 to 17 times more accurate than the fully implicit scheme, the gap widening as the grid is refined.

## 2. Rannacher smoothing

With ten large time steps, plain Crank-Nicolson leaves an oscillating gamma near the strike: the kink of the payoff is never damped, because CN's amplification factor tends to −1 for high frequencies. Two implicit half-steps at the start remove the oscillation (error more than 10 times smaller) at almost no cost. On the price alone, the difference is invisible; on gamma, it decides whether a risk report is usable.

## 3. Early exercise of SPY puts (spot 702.6, March 2027, SOFR 3.91%, dividend yield 1.2%, SVI vols)

| Strike (% of spot) | Vol | European | American | Premium | % of European | Exercise today below |
|---|---|---|---|---|---|---|
| 80% | 33.4% | 4.31 | 4.33 | 0.02 | 0.5% | 410 |
| 90% | 26.4% | 9.95 | 10.03 | 0.08 | 0.8% | 499 |
| 100% | 19.9% | 25.98 | 26.38 | 0.40 | 1.5% | 594 |
| 110% | 15.0% | 68.19 | 70.94 | 2.75 | 4.0% | 686 |
| 120% | 14.2% | 134.15 | 140.36 | 6.20 | 4.6% | 754 |

At about 4% rates, a deep in-the-money put is worth 4 to 5% more when it can be exercised early: the holder wants the strike now to earn interest on it. Pricing SPY puts with a European model would leave $6 per contract-share on the table at the 120% strike.

## 4. American calls and dividends (illustrative: spot 680, strike 500, dividend $2, vol 20%)

| Ex-date before expiry | Interest on the strike until expiry | Exercise rule D > K(1 − e^(−rτ)) | American − European |
|---|---|---|---|
| 5 days | 0.27 | exercise | +1.71 |
| 21 days | 1.12 | exercise | +0.86 |
| 42 days | 2.24 | hold | 0 |

Exercising a deep in-the-money call the day before the ex-date captures the dividend; the cost is the interest on the strike paid early. The PDE finds exactly the rule from Merton's argument.

## 5. The whole SPX smile from one forward PDE

Using the SVI fit of doc 04 and total variance proportional to time, Dupire's formula in total variance gives a local volatility; one forward PDE solve (800 strikes × 400 steps, 0.07 s) then prices every March call.

| Strike / forward | 70% | 80% | 90% | 100% | 110% | 115% | 120% | 125% | 130% |
|---|---|---|---|---|---|---|---|---|---|
| SVI vol | 40.4 | 33.0 | 25.9 | 19.5 | 14.8 | 13.9 | 14.4 | 16.3 | 19.4 |
| Dupire PDE vol | 40.4 | 33.0 | 25.9 | 19.5 | 14.8 | 13.9 | 14.3 | 15.5 | 16.7 |
| Error (vol pts) | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | −0.002 | −0.09 | −0.80 | −2.65 |

From 70% to 115% the forward PDE reproduces the market smile to a thousandth of a vol point. Beyond 120%, it refuses to, and it is right to. The SVI fitted on 50% to 130% has Durrleman g < 0 between 2.0 and 4.5 times the forward, a region doc 04 did not check (its grid stopped at 1.65 times the forward). That negative density makes SVI call prices rise with strike above 125% of the forward (0.72 at 125%, 0.96 at 130%), a vertical-spread arbitrage. A local volatility model cannot produce an arbitrage, so its prices diverge from SVI exactly where SVI is wrong. Doc 04 now carries a correction note; an arbitrage-free wing (constrained SVI or SSVI) is on the roadmap.

## What a trader takes away

- Trees for European and American vanillas, PDEs for everything with boundaries, dividends or local volatility.
- Always start Crank-Nicolson with implicit steps, or the gammas will lie.
- Early exercise matters for single-name and ETF puts at today's rates, and for calls just before dividends.
- A forward PDE prices the whole strip in one solve, and it also tests a fitted smile for arbitrage.
