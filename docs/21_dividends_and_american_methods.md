# 21. Discrete dividends, the American integral equation, implied trees, adaptive meshes

Roadmap: Parts 1 and 2 (remaining items). Code: `src/edlab/formulas/dividends_bs.py`, `src/edlab/methods/american.py`, `src/edlab/methods/trees_adv.py`; a bug fix in `src/edlab/methods/pde.py`. Tests: `tests/test_dividends_american.py`. Experiment: `experiments/e21_dividends_american.py`.

## Questions

1. How wrong are the quick fixes for discrete dividends?
2. On 17 December 2026, the day before SPY went ex-dividend ($2.337), which SPY calls should have been exercised?
3. Can the American price be computed exactly and fast?
4. Can a tree be built to reproduce the whole SPX smile?

## Methods

- **Dividend models for European options.** Escrowed (S minus the PV of dividends), strike-adjusted (dividends added to the strike), Bos-Vandermark (split between spot and strike by timing), and the Haug-Haug-Lewis integral: the price before the ex-date is the expectation of the post-dividend Black-Scholes price, integrated numerically with breakpoints where the payoff kinks. Under a spot that is lognormal between dividends, this is exact.
- **Dividend trees.** The non-recombining tree starts a new recombining sub-tree from every node at the ex-date. The interpolated tree (in the spirit of Vellekoop-Nieuwenhuis) stays recombining and interpolates the value at S − D across nodes.
- **American options by integral equation** (Andersen-Lake-Offengelden). The exercise boundary B(τ) solves Kim's integral equation. Rewritten as a fixed point, B = K e^{−(r−q)τ} N(B)/D(B) (FP-A and FP-B forms), it is solved on Chebyshev nodes in √τ with Gauss-Legendre quadrature; the price is the European price plus the early-exercise integral. Calls follow from put-call symmetry.
- **Implied trinomial tree** (Derman-Kani-Chriss). A fixed trinomial state space; at each step, the up (or down) probability of each node is read from the market call (or put) price struck at the next level's middle node, and the other probability from the forward. The tree reprices every node-struck option by construction, and its transition variances give the local volatility.
- **Adaptive mesh** (Figlewski-Gao). A trinomial lattice with a fine sub-lattice (half the spacing, a quarter of the step) over the last step around the strike, where the payoff kink causes most of the error.

## Validation

| Test | Result |
|---|---|
| Haug-Haug-Lewis vs 10⁶-path Monte Carlo and the PDE | within 4 s.e. and 2·10⁻³ |
| Escrowed < exact < strike-adjusted; Bos-Vandermark within a tenth of the escrowed error | holds |
| PDE price stable with the grid (200 to 1,600 steps) | within 2·10⁻³ |
| Non-recombining and interpolated trees, European and American | within 0.01 of HHL and the PDE |
| ALO American put, reference 6.090357 | 6.090365 in 17 iterations (15 ms); FP-A and FP-B both correct; boundary decreasing, B(0) = K |
| ALO vs PDE on three other cases and on a call | within 2·10⁻⁴ |
| Adaptive mesh | error below 65% of the plain trinomial at 25, 50 and 100 steps |
| Implied trinomial on a skewed smile | reprices every node-struck call to 10⁻⁸; local vol decreasing in spot; flat smile gives flat local vol |
| Mutations (HHL drift, ALO numerator and denominator weights, dividend shift in trees, ex-dividend spot, DKC denominator, AMM graft, dividend applied once) | each detected |

**A bug found on the way.** The PDE applied a discrete dividend twice when the ex-date fell exactly on a time step, because of floating-point rounding in the step test: the price dropped from 10.20 to 8.32 at 800 and 1,600 steps, while 200 and 400 steps were right. Each dividend is now applied once. The values published in doc 12 were rechecked and do not change.

## 1. Discrete dividends on SPY (spot 719.14, rate 4.56%, vol 19%, quarterly $1.90)

Error against the exact PDE price:

| Maturity | Strike | Exact | Escrowed | Strike-adjusted | Bos-Vandermark | HHL |
|---|---|---|---|---|---|---|
| 3 months (one dividend, just before expiry) | 90% | 81.00 | −0.034 | +0.0005 | +0.0001 | 0.0000 |
| | 100% | 30.38 | **−0.070** | +0.0009 | 0.0000 | 0.0000 |
| | 110% | 7.05 | −0.047 | +0.0006 | 0.0000 | +0.0001 |
| 1 year (four dividends) | 90% | 110.41 | −0.26 | +0.17 | +0.005 | |
| | 100% | 66.52 | **−0.34** | **+0.21** | +0.001 | |
| | 110% | 36.59 | −0.33 | +0.20 | −0.003 | |

The escrowed model, the textbook default, underprices a one-year ATM SPY call by $0.34, about 1.7 vol points of vega. The error grows with the number of dividends and with how early they fall, because removing them from the spot today also removes their volatility. Bos-Vandermark fixes almost all of it at no cost.

## 2. Exercising SPY calls the day before the ex-date

Exercise on 17 December is optimal when the intrinsic value S − K beats holding the option on the ex-dividend stock.

| Expiry | Highest strike to exercise | Bound from interest alone, D > K(1 − e^(−rτ)) |
|---|---|---|
| 15 Jan 2027 | **625** | 646 |
| 19 Mar 2027 | none | 204 |
| 17 Jun 2027 | none | 104 |

For January calls, exercising captured the $2.34 dividend at a cost of the interest on the strike and of the embedded put. Below 625 the trade was worth it (at a 500 strike: exercise 219.14, hold 218.61). The interest-only rule says 646; the put value lowers the threshold by 21 points. For longer expiries the interest on the strike exceeds the dividend at any plausible strike, so nobody should exercise. Option holders who forget this transfer money to market makers short those calls every quarter.

## 3. American puts on SPY: accuracy and cost (March 2027, reference: PDE with 3,000 × 3,000)

| Method | 90% put error | ATM error | 110% put error | Time |
|---|---|---|---|---|
| **ALO integral equation** | **+0.00005** | **+0.00006** | **+0.00003** | 15 ms |
| PDE 400 × 400 | −0.0014 | −0.0020 | −0.0012 | 60 ms |
| Leisen-Reimer tree, 1,001 steps | +0.0008 | +0.0006 | −0.0017 | 19 ms |
| Trinomial, 200 steps | +0.011 | −0.034 | −0.008 | 2 ms |
| Trinomial with adaptive mesh, 200 steps | −0.0004 | −0.011 | −0.007 | 2 ms |
| Barone-Adesi-Whaley | +0.023 | −0.047 | −0.21 | 2 ms |
| Bjerksund-Stensland 2002 | −0.041 | −0.13 | −0.095 | 3 ms |

ALO is 25 to 40 times more accurate than a 400-step PDE in a quarter of the time. It replaces the Ju-Zhong approximation on the roadmap, which would only improve on Barone-Adesi-Whaley. The adaptive mesh cuts the trinomial error by a factor of up to 25 at almost no cost, as Figlewski and Gao promised.

## 4. An implied tree on the real SPX surface fails

On the synthetic skew, the implied trinomial reprices every option exactly. Built from the arbitrage-free SSVI surface of doc 16 (40 steps to March 2027), it overwrites 1,013 transition probabilities that came out negative, and misprices node-struck calls by up to 150 index points. The failure starts at the very first steps: at short maturities, the SPX right wing implies so little variance above the spot that a trinomial node cannot reach the forward with positive probabilities. Implied trees work on gentle smiles. On index skews, desks calibrate local vol on a PDE grid instead (Andreasen-Huge, Part 9), where the same information enters as a smooth function rather than node by node.

## What a trader takes away

- Never use the escrowed model past a few weeks: it misprices a one-year SPY call by more than a vol point.
- Check deep in-the-money calls the day before every ex-date. It is a few cents per share, every quarter, on every such position.
- ALO gives exact American prices in milliseconds.
- Implied trees are a teaching device. On real index skews they break.
