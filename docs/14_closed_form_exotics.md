# 14. Closed-form exotics, American approximations, and what the smile does to them

Roadmap: Part 1 (advanced items) and the first exotic items of Part 14. Code: `src/edlab/formulas/exotics.py`, digital payoffs and double barriers added to `src/edlab/methods/pde.py`. Tests: `tests/test_exotics.py`. Experiment: `experiments/e14_exotics.py`.

## Questions

1. Can the classical closed forms be trusted? Each is checked against an independent method, not against another formula.
2. How much does the skew change the price of an SPX digital?
3. How wrong is a Black-Scholes barrier price, and which vol should be used?
4. Are the American approximations good enough for SPY puts?

## Formulas and their independent checks

| Product | Formula | Independent check | Result |
|---|---|---|---|
| Cash- and asset-or-nothing | Black-Scholes | −∂C/∂K by finite difference; decomposition of the call | 10⁻⁷ |
| Gap, power | Black-Scholes on S^p | Monte Carlo (10⁶ paths) | 1% |
| Exchange option | Margrabe | Haug's example 2.1251 | 10⁻⁴ |
| Spread option | Kirk | 10⁶-path Monte Carlo; Margrabe when K = 0 | 0.03, exact |
| Quanto | drift adjustment −ρσ_Sσ_X | ρ = 0 gives the vanilla on the foreign forward; sign of the correlation effect | exact |
| Chooser | Rubinstein | Haug 6.1071; t → 0 gives max(C, P), t = T gives the straddle | 10⁻⁴, exact |
| Compound | Geske (bivariate normal) | Haug's put-on-call 21.1965; call-on-call by Monte Carlo over the first expiry | 3·10⁻⁴, 4 s.e. |
| Floating-strike lookbacks | Goldman-Sosin-Gatto | Monte Carlo with exact Brownian-bridge extremes (continuous monitoring, no bias) | 4 s.e. |
| Double knock-out | Ikeda-Kunitomo series | PDE with both barriers on the grid | 2·10⁻³ |
| One-touch / no-touch | reflection principle | bridge Monte Carlo; one-touch ≈ 2 × digital | 0.005 |
| Geometric Asian | continuous and discrete closed forms | Haug 4.6922; Monte Carlo; discrete → continuous | 10⁻⁴ |
| Arithmetic Asian | Levy moment matching | Monte Carlo with the geometric control variate | 1% |
| Basket | two-moment lognormal matching | 10⁶-path correlated Monte Carlo | 2% |
| CEV | Schroder (noncentral χ²) | PDE with σ(S) = σS^(α−1) | 2·10⁻³ |
| American | Barone-Adesi-Whaley, Bjerksund-Stensland 2002 | PDE with penalty | 2.5%, 1.5% |

Several Haug reference values remembered from the literature turned out to belong to different parameter sets (lookback, double barrier); the tests rely only on values reproduced by an independent method. The mutation check caught every sign or exponent change but one: replacing the golden-ratio split time of Bjerksund-Stensland by T/2 stays within tolerance. That is a near-equivalent variant of the method, so no test should be expected to catch it.

## 1. SPX digitals: the skew is a third of the price (March 2027)

![Digitals and touches](../results/e14_exotics.png)

| Strike / forward | Vol at strike | Black with the strike's vol | With skew (−dC/dK on SVI) | Local vol PDE | Skew adjustment |
|---|---|---|---|---|---|
| 85% | 29.0% | 83.3% | 90.6% | 90.6% | +7.3 pts |
| 95% | 23.0% | 64.3% | 75.7% | 75.7% | +11.4 pts |
| 100% | 19.5% | 47.4% | **59.2%** | 59.2% | **+11.7 pts** |
| 105% | 16.8% | 26.7% | 35.1% | 35.1% | +8.4 pts |
| 110% | 14.8% | 9.5% | 12.4% | 12.5% | +2.9 pts |

A digital is a tight call spread, so its value depends on how the vol changes with the strike: digital = Black digital − vega × ∂σ/∂K. With the SPX skew of −0.58 vol per unit log-moneyness, the at-the-money digital call is worth 59.2% of its payout, not 47.4%. A desk that priced it with Black at the strike's vol would sell it 12 points too cheap. The local volatility PDE reproduces the skew-adjusted value to 0.05 points, as it must, since local vol fits every vanilla.

## 2. Barrier model risk: down one-touch on the S&P 500 to March 2027

| Barrier / spot | Vol at the barrier | Black, ATM vol | Black, barrier vol | Local vol PDE |
|---|---|---|---|---|
| 95% | 23.3% | 57.4% | 64.5% | 54.6% |
| 90% | 26.7% | 26.3% | 42.5% | 31.0% |
| 85% | 30.1% | 8.9% | 28.5% | 18.4% |
| 80% | 33.7% | **2.0%** | **19.5%** | **11.3%** |
| 70% | 41.1% | 0.02% | 9.5% | 4.7% |

For a touch at 80% of spot, Black at ATM vol says 2%, Black at the barrier's vol says 19.5%, and local vol, which fits the whole smile, says 11.3%. No single Black vol gives the right price: a barrier is path-dependent, and the path to the barrier runs through every strike between spot and barrier. Local vol is not the final answer either: it fits today's smile but implies a forward skew that flattens too fast, and stochastic vol models give yet another number (Part 9). This is the reason exotic desks keep model reserves on barriers.

## 3. An exotic price sheet on SPX (spot 6,988, March 2027, ATM vol 19.5%, Black-Scholes)

| Product | Index points | % of spot | Ratio to the ATM call |
|---|---|---|---|
| ATM call | 321.1 | 4.59% | 1.00 |
| Asian call, 13 weekly fixings | 192.4 | 2.75% | 0.60 |
| Asian call, continuous geometric | 178.0 | 2.55% | 0.55 |
| Lookback call (buy at the low) | 578.8 | 8.28% | 1.80 |
| Lookback put (sell at the high) | 525.6 | 7.52% | 1.64 |
| Chooser (call or put decided in 1 month) | 436.9 | 6.25% | 1.36 |
| Straddle | 554.7 | 7.94% | 1.73 |
| Call on a 3-month call, decided in 1 month | 196.1 | 2.81% | 0.61 |
| Double knock-out call 85%-115% | 130.4 | 1.87% | 0.41 |

Averaging divides the variance by about three, which is why an Asian costs 60% of the vanilla. A lookback costs nearly two calls. A chooser sits between a call and a straddle. The compound option buys the right to decide in a month for 61% of the call price.

## 4. American approximations on SPY puts (error as a share of the early-exercise premium)

| Strike / spot | PDE | BAW | BS2002 | BAW error | BS2002 error |
|---|---|---|---|---|---|
| 80% | 4.334 | 4.357 | 4.321 | +115% | −64% |
| 90% | 10.030 | 10.053 | 9.989 | +31% | −53% |
| 100% | 26.382 | 26.335 | 26.254 | −12% | −32% |
| 105% | 43.844 | 43.664 | 43.659 | −17% | −18% |
| 110% | 70.938 | 70.727 | 70.843 | −8% | −3% |

Both approximations are within 0.7% of the option price, which explains their popularity, but they get the early-exercise premium itself wrong by 3% to 115%. When the early-exercise premium is the quantity traded (dividend plays, deep in-the-money puts at high rates), use a PDE or a 1,000-step tree.

## What a trader takes away

- Never price a digital or a tight spread with a single vol: the skew term is a third of an ATM SPX digital.
- Barrier prices depend on the model, not only on the vol. A barrier quoted from one Black vol can be off by a factor of ten.
- Closed forms are only as good as their independent checks.
