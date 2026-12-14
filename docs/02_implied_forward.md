# 02. The forward implied by the option market

Roadmap: Part 0 (market infrastructure). Code: `src/edlab/market/parity.py`. Tests: `tests/test_parity.py`. Experiment: `experiments/e02_spx_implied_forward.py`.

## Questions

1. Can the forward, the financing rate and the dividends be read from option prices alone?
2. How precise is each of these numbers?
3. On real S&P 500 options, does the option-implied forward agree with spot plus carry, and with the futures market?

## Method

Put-call parity for European options holds without any model:

    C(K) − P(K) = DF · (F − K)

Across strikes, C − P is therefore a straight line in K. Its slope is −DF, the discount factor of the option market, and its intercept is DF·F. A weighted least-squares fit over all strikes gives both at once. Each strike is weighted by 1 / (spread of C − P)², so tight quotes count more. Quotes whose residual exceeds 4 robust standard deviations (median absolute deviation) are rejected, and the fit is repeated until the set of strikes stops changing.

From the fit:

- implied rate r = −ln(DF) / T: the financing rate embedded in the options, the same rate as a box spread;
- carry r − q = ln(F / S) / T, which needs a spot synchronous with the quotes;
- dividend yield q = r − carry.

## Validation on synthetic prices

| Test | Result |
|---|---|
| Exact Black-Scholes prices | forward, rate and dividend yield recovered to 1e−12 |
| Three corrupted quotes (+180, −95, +60) | the three are rejected, all others kept, forward exact |
| ±0.50 uniform noise on every price, 200 draws, 41 strikes | forward error 0.06 index points (standard deviation); rate error 4 bp |

The forward is pinned down almost perfectly, but the rate is not. The rate comes from the slope of the line, and a slope estimated over 2,000 index points of strikes is far less precise than its level.

## Real data: SPX, 14 December 2026, expiry 19 March 2027

Source: Yahoo Finance option chain (15-minute delayed quotes, end of day), S&P 500 close 6,984.58, E-mini S&P 500 March 2027 future close 7,076.5, SOFR 3.91% on 9 December. T = 95 days / 365. The raw quotes are not committed to the repository.

![SPX implied forward](../results/e02_spx_implied_forward.png)

| Quantity | Value |
|---|---|
| Strike pairs with a call and a put quoted | 157 |
| Pairs kept after cleaning | 117 |
| **Option-implied forward** | **7,076.16** |
| **E-mini March 2027 future** | **7,076.50** |
| Option-implied rate (box rate) | 4.84% (4.67% to 4.84% across subsets, standard error 2 to 9 bp) |
| SOFR, 9 December | 3.91% |
| Parity residual, median absolute | 0.23 index points |
| Bid-ask of C − P, median | 2.97 index points |

### Finding 1: options and futures agree to 0.3 index points

Two different markets, analysed independently, give the same forward to within 0.005%. Restricting the fit to strikes near the money, or to one contract family, moves the forward by at most 0.1 point.

### Finding 2: the cash close is not synchronous with the quotes

Taking the close of 6,984.58 at face value, the forward implies a carry of 5.0% per year and a negative dividend yield, which is impossible. The S&P 500 lost 26 points in its last 15 minutes, on four times the usual volume (the closing auction), and the end-of-day option quotes and the future do not reflect that move. With r = 4.84% and a dividend yield between 1.0% and 1.4%, the spot consistent with the forward lies between 7,006 and 7,013. The index traded at those levels between 15:15 and 15:45 New York time.

### Finding 3: the option market finances at about 4.8%

The implied rate is well above the overnight SOFR of 3.91%, and the gap is not noise. Two effects are at work. First, the Federal Reserve raised its target range to 4.00% to 4.25% on 9 December, so the expected average overnight rate over the next three months is higher than the last fixing. Second, box spreads usually trade at a premium to SOFR, because they tie up balance sheet and margin. Separating the two requires the term SOFR curve, which is the next step of Part 0. Confidence that the gap is real: high. Confidence in its split between the two causes: low for now.

### Data cleaning

Yahoo merges two contract families on the same page: SPX (AM settlement at the open on 19 March) and SPXW (PM settlement at the close). Some rows are plainly stale: a 6,600 call quoted 880 while the 6,550 call is quoted 653, which violates the rule that a lower strike call is always worth more. The robust fit rejects these rows without any manual selection. The rejection is strict: a few far-from-the-money pairs that lie on the line by eye are also rejected, because their residuals are large relative to the 0.23-point median.

## What a trader takes away

- Read the forward from the options, not from the cash index. It is the most precise number on the screen, it matches the futures market, and it is synchronous with the option quotes by construction.
- A spot taken from a different moment than the option quotes produces fake carry, fake dividends and, later, a fake skew. Desks quote everything on the forward for this reason.
- The financing rate inside options is a market price of its own, here about 90 bp above the last overnight fixing. Using SOFR blindly would misprice long-dated options and box spreads.

## Next steps

- Implied dividends from two expiries: the ratio of two forwards gives the carry between them without any spot.
- A collector that saves end-of-day chains every day, to build our own history.
- Term structure of the implied rate across expiries, compared with term SOFR.
