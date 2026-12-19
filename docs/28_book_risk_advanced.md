# 28. Book risk beyond the Greeks: buckets, shadow Greeks, PCA scenarios, VaR backtests, FRTB PLA, margin

Doc 8 measured a five-leg SPX book with Black-Scholes Greeks, a spot-vol grid and VaR. A real index options book spans several expiries and strikes, is priced off a surface, and is judged by regulators on whether its risk model explains its P&L. This doc takes an eleven-leg book across the four SPX expiries of 14 December 2026, prices it off the arbitrage-free SVI surface of doc 23, and runs the risk reports a desk head and a risk manager read every morning.

The book (contracts of 100 × index): short 95% January puts (300), short 90% March puts (400), short March ATM straddles (150), long 105% March calls (200), long 85% June puts (250), long June ATM calls (300), short 110% June calls (200), short 80% December puts (200), long December ATM straddles (150). It is delta-hedged with the index under sticky strike. Its value is −$209 million (net short premium); it earns $97,800 of theta a day.

Code: `src/edlab/risk/surface_risk.py` (`SurfaceBook`), `backtest.py`, `margin.py`. Experiment: `experiments/e28_book_risk_advanced.py`; results in `results/e28_book_risk_advanced.json`.

## 1. Shadow Greeks: the delta depends on how the smile moves

The book is delta-neutral if the smile stays fixed in strike when the index moves. Doc 24 measured that the SPX ATM vol actually moves 1.5 times as fast as sticky strike implies (skew-stickiness ratio R = 1.5 since 2004, 2.1 over the last two years). Repricing the whole book with the surface shifted accordingly:

| Smile dynamics | Dollar delta | Dollar gamma (P&L of a 1% move) |
|---|---|---|
| Sticky moneyness (R = 0) | −$7.8 million | −$22,000 |
| Sticky strike (R = 1) | $0 | −$48,000 |
| Historical (R = 1.5) | +$3.9 million | −$64,000 |
| Last two years (R = 2.1) | +$8.6 million | −$85,000 |

The "delta-neutral" book is long $3.9 million of index under the dynamics the market has shown for twenty years, about 560 index units. The short-gamma exposure is also 30 to 75% larger than the sticky-strike number. A desk that hedges with sticky-strike delta is systematically long the market going into sell-offs, which is when the short puts are already losing.

## 2. Vega buckets: a long-vega book that is short vega

| Expiry | Vega per vol point |
|---|---|
| 15 Jan 2027 (1 month) | −$191,000 |
| 19 Mar 2027 (3 months) | −$574,000 |
| 17 Jun 2027 (6 months) | +$619,000 |
| 17 Dec 2027 (1 year) | +$478,000 |
| **Total** | **+$331,000** |
| Normalized to 3 months (each bucket × √(0.25/T)) | **−$213,000** |

Front-month vols move more than back-month vols: in the level factor of section 3, a 1-point move of 3-month vol comes with 1.6 points at one month and 0.7 at six months. Weighting each bucket by √(T_ref/T) turns the book's apparent +$331,000 of vega into −$213,000. The headline number has the wrong sign.

By delta (piecewise-linear weights between the 10, 25, 50, 25 and 10-delta nodes, which sum exactly to the total vega):

| 10d put | 25d put | ATM | 25d call | 10d call |
|---|---|---|---|---|
| −$201,000 | −$256,000 | +$884,000 | −$20,000 | −$72,000 |

The book is long ATM vol and short the wings: short skew and short convexity. A parallel vol hedge would leave the $457,000 of put-wing vega untouched.

## 3. Scenarios from PCA of the vol term structure

PCA of daily changes of VIX9D, VIX, VIX3M and VIX6M (in vol points, 2011 to 2026): level explains 96.1% of the variance, slope 3.3% and curvature 0.5%. The level factor loads 0.78 / 0.49 / 0.31 / 0.22 from 9 days to 6 months: it is itself a steepening. Two-standard-deviation daily scenarios, interpolated to the book's expiries:

| Scenario | Vol moves (9d / 30d / 3m / 6m, points) | Book P&L |
|---|---|---|
| Level up | +5.9 / +3.7 / +2.3 / +1.7 | −$224,000 |
| Level down | −5.9 / −3.7 / −2.3 / −1.7 | +$109,000 |
| Slope up | +0.8 / −0.5 / −0.8 / −0.7 | −$225,000 |
| Curvature up | −0.1 / +0.4 / −0.2 / −0.3 | −$267,000 |
| Parallel +2 points (for comparison) | +2 / +2 / +2 / +2 | **+$642,000** |

The scenario that actually happens when vol rises (front up much more than back) loses money; the parallel shock that a naive risk report would show makes money. The book is also as exposed to the small slope and curvature factors as to the level, because its long and short vega nearly cancel in the level direction.

## 4. VaR backtesting, 2012 to 2026

Daily P&L of the book (full revaluation with the day's SPX return and the day's VIX term structure change, 3,759 days) against a 99% historical-simulation VaR on the previous 250 days, and against a parametric EWMA-normal VaR:

| Test | Historical simulation | Parametric EWMA normal |
|---|---|---|
| Exceptions (expected 37.6) | 55 | 81 |
| Kupiec unconditional coverage, p-value | 0.008 | 7 × 10⁻¹⁰ |
| P(exception after an exception) / after a quiet day | 16.4% / 1.2% | 7.4% / 2.0% |
| Christoffersen independence, p-value | 5 × 10⁻⁸ | 0.009 |
| Last 250 days | 4 exceptions, Basel green | |

Both models are rejected over the full period. The normal model underestimates the tail of a short-option book, whose P&L has a skewness of −10.6. Historical simulation gets the frequency closer but its exceptions cluster: once the book has a bad day, the probability of another one the next day rises from 1.2% to 16.4%, because the 250-day window adapts too slowly to a new vol regime. Over the last year the model sits in the Basel green zone with 4 exceptions, which says nothing about the next crisis.

The five worst days show where the book loses:

| Date | SPX | VIX | Book P&L | VaR that morning |
|---|---|---|---|---|
| 16 Mar 2020 | −12.8% | +24.9 | −$12.5 million | $4.5 million |
| 12 Mar 2020 | −10.0% | +21.6 | −$9.2 million | $1.9 million |
| 9 Apr 2025 | +9.1% | −18.7 | −$7.2 million | $2.4 million |
| 13 Mar 2020 | +8.9% | −17.6 | −$6.2 million | $2.9 million |
| 9 Mar 2020 | −7.9% | +12.5 | −$5.5 million | $1.3 million |

Two of the five worst days are rallies: a short-gamma book loses on any large move, and on 9 April 2025 the collapse of front vols hit the long back-month vega at the same time.

## 5. FRTB P&L attribution test

Under FRTB, a desk keeps its internal model only if the risk model's P&L (RTPL) tracks the front office's hypothetical P&L (HPL) over the last 250 days: Spearman correlation of at least 0.80 and Kolmogorov-Smirnov distance of at most 0.09 for the green zone; below 0.70 or above 0.12 is red.

| Risk model (RTPL) | Spearman | KS | Zone, last 250 days | Rolling yearly windows since 2011: green / amber / red |
|---|---|---|---|---|
| Full revaluation, one parallel vol factor (VIX) | −0.40 | 0.28 | red | 0 / 0 / 60 |
| Delta-gamma-vega with one parallel vol factor | −0.41 | 0.28 | red | 0 / 0 / 60 |
| Delta-gamma with vega bucketed by expiry | 0.91 | 0.096 | amber | 20 / 31 / 9 |

A risk model with a single vol factor fails every window, with a negative correlation, because this book's P&L is driven by the shape of the term structure and that model sees only its level. Bucketing vega by expiry fixes the correlation (0.91), and the remaining KS failures come from the missing cross terms (vanna, volga) on large days. Under FRTB the first model would push the desk onto the standardized approach, with a much larger capital charge.

## 6. Margin

| Margin method | Whole book | One short 25-delta March put (6,650) |
|---|---|---|
| Premium received | | $15,300 |
| Reg T strategy-based (15% of index less OTM amount, minimum 10%) | $124 million (shorts summed, no offsets) | $86,300 |
| Portfolio margin: worst loss over −8% to +6% in 11 steps | $3.7 million | $21,700 |
| Portfolio margin with vol shocks of −3 / +5 points | $4.2 million | $28,200 |
| SPAN-like: ±6% scan in thirds, ±3 vol points, two ±18% extreme moves at 35% | $6.1 million | $22,400 |

Strategy-based margin ignores every offset in the book and asks 33 times more than a risk-based method. For a single short put the ratio is about four. Risk-based margin is what lets a market maker run a large hedged book, and also why its margin can multiply overnight: the −8% scenario of portfolio margin is a little more than half of 16 March 2020.

Against illustrative limits of $2 million of vega and $500,000 of 1% gamma, the book uses 17% and 10%; the limits a desk actually needs are on bucketed and normalized vega, where this book's risk sits.

## What a trader takes away

- Compute delta under the smile dynamics the market shows. On the SPX, sticky-strike delta leaves a short-vol book long the market.
- Report vega by expiry, normalized by √T, and by delta. A book can be long total vega and short every vega that matters.
- Use PCA scenarios, not parallel shifts: the market's vol move is a steepening.
- Backtest VaR for frequency and clustering. Historical simulation passes in calm years and fails in clusters.
- A risk model needs the risk factors that drive the P&L; FRTB's PLA test makes that a capital question.
- Reg T margin ignores hedges; portfolio margin and SPAN price them, and reprice them when the market moves.
