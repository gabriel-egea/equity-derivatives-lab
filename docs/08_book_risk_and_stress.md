# 08. Risk of an options book: Greeks, scenarios, stress replays and VaR

Roadmap: Part 10 (risk and book management). Code: `src/edlab/risk/book.py`. Tests: `tests/test_book.py`. Experiment: `experiments/e08_spx_book_risk.py`.

## Questions

1. What does the risk of a realistic dealer book of SPX options look like?
2. How much would it have lost on the worst days of the last twenty years?
3. Can a delta-gamma approximation be trusted for its Value-at-Risk?

## Method

`Book` holds option positions (strike, expiry, call or put, quantity, implied vol) and a stock or futures hedge. It returns the aggregated Greeks, cash Greeks (dollar delta, dollar gamma for a 1% move, vega per vol point, theta per day), vega by expiry, a spot x vol scenario grid, a one-day P&L explain (delta, gamma, vega, theta, vanna, volga and the unexplained rest) and historical P&L by full revaluation or by Taylor approximation. `var_es` computes historical Value-at-Risk and Expected Shortfall.

**Scenario convention.** Implied vols move in parallel by the change in the VIX that day (sticky strike). Real skews steepen in sell-offs, so the losses below understate what a skewed book would really lose.

## Validation

| Test | Result |
|---|---|
| One-option book | equals the closed-form price and Greeks |
| Long call + short put (synthetic forward) | zero gamma, zero vega, delta e^{−qT} |
| Delta hedge | delta zero, scenario grid zero at the origin |
| Short straddle, hedged | loses on both a rise and a fall |
| P&L explain | residual below 1% of the P&L for a small move, ten times larger for a 10% move |
| Delta-gamma vs full revaluation | equal for small moves |
| VaR and ES of a standard normal | 2.33 and 2.67 |
| Mutation: gamma term without the ½ | test fails |

## The book (SPX March 2027, real forward, rate and SVI smile, 100 index multiplier)

A typical dealer position after client flow: clients bought protection (the dealer is short 400 puts at 90% and 200 at 95% of the forward), the dealer sold an at-the-money straddle (100 calls and 100 puts) and bought 300 calls at 105% from overwriting funds. Delta-hedged with 224 index units.

| Cash Greek | Value |
|---|---|
| Dollar delta | 0 (hedged) |
| Dollar gamma, 1% move | −$35,900 |
| Vega per vol point | **−$555,300** |
| Theta per day | **+$62,500** |

The book earns about $62,500 a day if nothing happens, and loses $555,000 for each point of implied volatility.

## One-day scenario grid ($ million)

![Scenario grid](../results/e08_spx_book_risk.png)

A 2% move with no vol change costs almost nothing. A vol spike is what hurts: +10 vol points cost $5.6 million with the index unchanged, and −20% on the index with +30 vol points costs $42 million.

## Stress replays: the real worst days, applied to today's book

| Day | S&P 500 | VIX | Full revaluation | Delta-gamma | + vega | Vanna term |
|---|---|---|---|---|---|---|
| 16 Mar 2020 | −12.0% | +24.9 | **−$26.2M** | −$5.1M | −$18.9M | −$16.5M |
| 12 Mar 2020 | −9.5% | +21.6 | −$20.8M | −$3.2M | −$15.1M | −$11.4M |
| 15 Oct 2008 | −9.0% | +14.1 | −$15.1M | −$2.8M | −$10.7M | −$7.1M |
| 5 Feb 2018 (Volmageddon) | −4.1% | +20.0 | −$14.5M | −$0.5M | −$11.6M | −$4.5M |
| 24 Aug 2015 | −3.9% | +12.7 | −$9.5M | −$0.5M | −$7.5M | −$2.8M |
| 10 Dec 2026 | −2.9% | +5.5 | −$4.0M | −$0.2M | −$3.3M | −$0.9M |
| 13 Sep 2022 (CPI) | −4.3% | +3.4 | −$3.2M | −$0.6M | −$2.5M | −$0.8M |
| 13 Oct 2008 (rally) | +11.6% | −15.0 | −$2.6M | −$4.7M | +$3.6M | −$9.6M |

Three lessons:

1. **Vega dominates.** On Volmageddon the index fell only 4%, but the VIX doubled: delta-gamma sees a $0.5 million loss, the book loses $14.5 million.
2. **The cross term matters.** Spot falling while volatility rises makes the short puts lose more than the sum of their separate gamma and vega losses. On 16 March 2020 the vanna term alone is −$16.5 million.
3. **A short-gamma book loses on rallies too.** On 13 October 2008 volatility collapsed by 15 points, which should have helped a short-vega book, yet it still lost $2.6 million on the 11.6% rally.

## Historical one-day risk, 2008 to 2026 (4,700 days)

| Method | VaR 99% | ES 99% | ES 97.5% |
|---|---|---|---|
| **Full revaluation** | **$5.1M** | **$8.8M** | $5.7M |
| Delta-gamma | $0.7M | $1.6M | $0.9M |
| Delta-gamma-vega | $4.1M | $6.7M | $4.5M |

A delta-gamma VaR understates the risk of this book by a factor of 7.6. Adding vega closes most of the gap but still misses 20%, the vanna and volga terms. The worst single-day error of the delta-gamma-vega approximation is $9.9 million. Desks that run large option books therefore use full revaluation, or at least second order in volatility, for their risk numbers. FRTB's Expected Shortfall at 97.5% is the regulatory version of the last column.

## What a trader takes away

- A short-vol book is a carry trade: steady theta, large losses concentrated on a few days when spot and vol move together.
- Never risk-manage an options book with delta and gamma alone: vega, and the spot-vol cross term, are where the money is lost.
- Stress tests on real days are easier to explain to a risk committee than a VaR number: "this book would have lost $26 million on 16 March 2020".
