# 20. Market infrastructure: calendars, variance clock, curves, dividends, borrow, data pipeline

Roadmap: Part 0. Code: `src/edlab/market/calendar.py`, `curves.py`, `dividends.py`, `pipeline.py`, `scripts/collect_chain.py`. Tests: `tests/test_infrastructure.py`. Experiment: `experiments/e20_infrastructure.py`.

## Questions

1. Is our exchange calendar right, day for day, over 22 years?
2. How much variance does a weekend carry, and what does that do to a short-dated option's theta?
3. What discount curve do SPX options imply, and what dividend yield?
4. What does a high borrow cost do to parity and to early exercise?
5. How dirty is a raw option chain?

## Tools

- **Calendar**: NYSE holidays built from rules (Easter for Good Friday, Juneteenth from 2022, weekend observance, New Year's Day on a Saturday not observed) plus the six special closures since 2004 (Reagan, Ford, Hurricane Sandy twice, G. H. W. Bush, Carter). Business days, the monthly expiry (third Friday, moved to Thursday when Friday is a holiday), day counts ACT/365F, ACT/360, 30/360 and BUS/252.
- **Variance clock**: a weight per calendar day (1 for a trading day, w for a weekend or holiday, extra weight for event days) giving the variance time between two dates.
- **Contract specifications** for SPX (AM-settled monthlies), SPXW (PM-settled, daily expiries, 0DTE), SPY (American, physical), ES options and OESX.
- **Curves**: discount curve with log-linear interpolation, zero and forward rates; OIS bootstrap from deposits and annual par swaps.
- **Dividends**: present value of discrete dividends, forward with discrete dividends, implied yield, trailing yield, projection of a quarterly schedule; implied borrow from the forward.
- **Pipeline**: quote cleaning (zero bids, crossed, too wide, stale last trade, parity outliers) with a report; microprice; Parquet storage; a snapshot collector (`scripts/collect_chain.py`, uses `yfinance` on a machine with internet access) to build our own chain history.

## Validation

| Test | Result |
|---|---|
| Easter 2024, 2025, 2027; NYSE 2027 holidays (Good Friday 26 Mar, Juneteenth Friday 18 Jun, 5 Jul, 24 Dec) | exact |
| Trading days in 2023 and 2024 | 250 and 252 |
| June 2027 expiry | Thursday 17 June, the date the Yahoo URL needed in doc 16 |
| Day counts, variance clock, vol conversion | exact |
| OIS bootstrap | reprices every par swap to 10⁻¹⁰ |
| Discrete dividends, implied yield, borrow, trailing yield, projection | exact |
| Cleaning report on a hand-built chain | each defect counted once |
| Parquet round trip, collector adapter | exact |
| Mutations (Good Friday offset, Juneteenth start year, expiry roll direction, swap equation, spread filter, forward sign) | each detected |

## 1. Calendar against 22 years of S&P 500 data

The rule-based calendar produces 5,774 trading days from 2 January 2004 to 14 December 2026; the SPX history has 5,774. No day is missing on either side.

## 2. The weekend in the variance clock (S&P 500, 2004 to 2026)

| Gap between closes | Count | Variance relative to a one-day gap |
|---|---|---|
| 1 day (normal) | | 1.00 (18.3% annualized vol) |
| 3 days (weekend) | 1,041 | **1.31** |
| 4 days (holiday weekend) | 155 | 0.94 |

A weekend adds 31% of a trading day's variance, so each non-trading day weighs about **0.15** trading days. Applied to an ATM one-week SPX straddle bought on Friday 18 December 2026 (expiring Thursday 24 December, 20% vol, priced 139.1):

| Clock | Share of variance left on Monday | Monday value, spot unchanged | Weekend decay |
|---|---|---|---|
| Calendar time | 50% | 98.4 | **40.7** |
| Trading days only | 75% | 120.5 | 18.6 |
| Measured weights (0.15 per weekend day) | 70% | 116.1 | **23.0** |

In calendar time, a seller of short-dated options would expect to collect 41 points over the weekend; measured market variance says 23. Desks quote short-dated vol in a business-day clock with event weights for this reason: otherwise implied vol appears to jump every Monday.

## 3. The curve and the dividends implied by SPX options

Discount factors from parity at the four expiries of doc 16 give zero rates of 4.56% (1 month), 4.78%, 5.03% and 5.12% (1 year), and forward rates of 4.90%, 5.29%, 5.20%. The 1-year zero rate sits 120 bp over the 3.91% SOFR reference, the box-rate gap already discussed in docs 10 and 16.

SPY paid $7.58 over the 12 months to 14 December 2026 (ex-dates 19 Dec 2025, 20 Mar, 18 Jun, 18 Sep 2026), a trailing yield of **1.09%** on $697.43 (range 0.84% to 4.00% over 2004 to 2026). The option-implied forward dividend yields were 1.69% (Jan to Mar), 1.01% (Mar to Jun) and 1.14% (Jun to Dec). The later windows match the SPY yield plus its 0.09% fee to within 10 bp; the first quarter is richer, partly a seasonal effect (the March window holds a SPY ex-date) and partly the quote-timing noise of a short window (confidence: moderate).

## 4. Borrow cost (6-month ATM option, 30% vol, 4.5% rate)

| Borrow | Forward | European call | American call | Call early-exercise premium | Put early-exercise premium |
|---|---|---|---|---|---|
| 0% | 102.3 | 9.51 | 9.51 | 0.00 | 0.20 |
| 5% | 99.8 | 8.13 | 8.18 | 0.06 | 0.02 |
| 20% | 92.5 | 4.83 | 5.71 | **0.88** | 0.00 |
| 50% | 79.7 | 1.34 | 3.22 | **1.88** | 0.00 |

A hard-to-borrow stock behaves like one with a large dividend yield: its forward falls below spot, calls get cheap relative to puts (parity C − P turns negative), and American calls become worth exercising early to sell the stock and collect the borrow fee. Parity on such names cannot be read with the general collateral rate.

## 5. How dirty is a raw chain (Yahoo, 14 December 2026, monthly SPX contracts)

| Expiry | Quotes | Zero bid | Too wide | Last trade before 7 Dec | Kept |
|---|---|---|---|---|---|
| Jan 2027 | 651 | 40 | 61 | 169 | 381 |
| Mar 2027 | 604 | 184 | 2 | 110 | 308 |
| Jun 2027 | 451 | 8 | 12 | 128 | 303 |
| Dec 2027 | 376 | 8 | 2 | 73 | 292 |

Between a third and a half of the raw rows are unusable. The March chain alone had 184 zero bids. Stale last trades flag the deep in-the-money quotes that distorted the box rates in doc 10.

## What a trader takes away

- Get the calendar right first: one wrong holiday shifts every short-dated expiry and theta.
- A weekend carries about a third of a day's variance. Weight non-trading days accordingly.
- Dividends and funding come out of option prices. They must be measured, not assumed.
- High borrow costs turn calls into early-exercise candidates.
- Clean every chain before fitting, and keep the cleaning report.
