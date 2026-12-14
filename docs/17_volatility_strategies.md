# 17. Volatility strategies: structures, variance swaps, the VIX from a chain, and honest backtests

Roadmap: Part 13. Code: `src/edlab/strategies/structures.py`, `variance.py`, `backtest.py`. Tests: `tests/test_strategies.py`. Experiment: `experiments/e17_vol_strategies.py`.

## Questions

1. What are the risks of the standard option structures on the real SPX surface?
2. Can the VIX be rebuilt from an SPX chain, and how far above ATM vol does a variance swap trade?
3. What did selling variance, selling delta-hedged straddles and buying tail protection return over 2004 to 2026?
4. How much of a backtest's Sharpe ratio survives the variants tried and a fat left tail?

## Tools

- `Structure` and builders: straddle, strangle, butterfly, iron condor, risk reversal, calendar, diagonal, ratio spread, seagull; payoff, value and Greeks with any vol function of strike and expiry (so the skew is priced).
- `vix_style_variance`: the CBOE VIX formula on a strike strip (K₀ just below the forward, average of call and put at K₀, the −(F/K₀ − 1)² correction); `fair_variance_from_smile`: the continuous Demeterfi-Derman-Kamal-Zou replication; `vol_swap_convexity` (Brockhaus-Long); `variance_swap_pnl` in vega notional.
- `performance`, `probabilistic_sharpe` and `deflated_sharpe` (Bailey and López de Prado): the probability that the true Sharpe exceeds a benchmark, accounting for skewness, kurtosis, sample length and the best of N trials.

## Validation

| Test | Result |
|---|---|
| Payoffs of all nine structures | exact |
| Greeks of a risk reversal | call minus put |
| Calendar | long vega, short gamma, positive theta |
| Skewed smile | makes the 90/110 risk reversal cheaper |
| Variance replication, flat vol | σ² to 10⁻⁴ (continuous) and 0.5% (VIX formula on a 1-point strip) |
| VIX formula vs continuous replication on a skewed smile | 1% |
| Vol swap convexity | matches E[√V] by Monte Carlo on lognormal variance to 1% |
| Expected maximum Sharpe of 10 trials | 1.575 (formula) vs 1.539 (exact) |
| Probabilistic Sharpe | lower for a negatively skewed series with the same mean and volatility |
| Mutations (call and put sides of the strip, convexity sign, skew term of PSR, Euler constant, butterfly body) | each detected |

## 1. Rebuilding the VIX from the January chain

| Expiry | Variance swap vol (replication) | ATM vol | Spread |
|---|---|---|---|
| 15 Jan 2027 (32 days) | **24.44%** | 20.30% | +4.1 pts |
| 19 Mar 2027 | 24.51% | 19.64% | +4.9 pts |
| 17 Jun 2027 | 25.01% | 19.82% | +5.2 pts |
| 17 Dec 2027 | 24.33% | 19.65% | +4.7 pts |

The VIX closed at **24.61** on 14 December 2026. Our 32-day replication from monthly SPX quotes gives 24.44, within 0.2 points, without the weekly expiries the CBOE uses to interpolate to exactly 30 days. A variance swap trades 4 to 5 vol points above at-the-money vol, because it is long every put in the strip, and the put wing is expensive: the skew of doc 16, expressed as one number. This is also why the gamma-scalping backtest of doc 09, which bought straddles at the VIX, overstated the cost of ATM volatility.

## 2. Structures on the SPX March 2027 surface (one lot, $100 multiplier, spot 6,989)

| Structure | Price | Delta per 1% | Gamma per 1% move | Vega per vol pt | Theta per day |
|---|---|---|---|---|---|
| ATM straddle | $57,227 | +$870 | +$268 | +$2,810 | −$302 |
| 90/110 strangle | $14,005 | −$137 | +$175 | +$1,786 | −$195 |
| 90/110 risk reversal (long call, short put) | −$5,316 | +$2,340 | +$41 | −$68 | +$29 |
| 95/100/105 call butterfly | $6,514 | −$379 | −$23 | −$289 | +$36 |
| Short 85/90/110/115 iron condor | −$6,928 (credit) | −$367 | −$88 | −$788 | +$72 |
| ATM calendar (Mar/Jun) | $15,943 | +$196 | −$41 | +$529 | +$42 |
| 95/85 put ratio 1x2 | $2,730 | −$375 | +$12 | −$168 | +$74 |
| Seagull 80/95/108 | $3,978 | −$3,022 | −$58 | −$365 | +$71 |

The SPX skew shows in the risk reversal: the 90% put costs $53 more than the 110% call per index point. Selling the downside to finance upside calls is a credit. The ratio spread and the seagull are hedges that turn short volatility in the tail.

## 3. Twenty-two years of systematic short volatility (monthly, 274 months, no look-ahead: VIX at the start close, realized vol over the next 21 trading days)

![Strategies](../results/e17_vol_strategies.png)

| Strategy | Mean per month | Hit rate | Worst month | Sharpe | Skew | Max drawdown |
|---|---|---|---|---|---|---|
| Short 1-month variance swap at the VIX (per vol point of vega) | +1.97 vol pts | 82% | **−78.4 pts** (Feb 2020) | 0.74 | **−4.9** | 12.4% at 10% vega/capital |
| Delta-hedged short ATM straddle (per unit notional, sold at the VIX) | +0.79% | 82% | −9.3% (Sep 2008) | 1.94 | −2.3 | 16.7% |
| Long 1-month 90% put every month (full notional) | −0.19% | 3% | −0.27% | −0.91 | +7.5 | 41.5% |
| Short variance + monthly 90% puts | +0.005% | 73% | −6.9% | 0.02 | −2.3 | 16.3% |

- **The premium is real, and so is the tail.** Selling variance at the VIX earned 2 vol points a month on average and was right 82% of the time. Five months (February 2020, September and October 2008, March 2020, and one more) gave back 26% of all the profits ever made. A strategy with skew −4.9 and excess kurtosis 31 cannot be judged by its Sharpe ratio.
- **Tail hedging is expensive and imprecise.** Buying a one-month 10% out-of-the-money put every month cost 1.8% of notional a year, priced on the surface's own skew (ATM at 83% of the VIX as measured in section 1, plus the one-month skew). It paid off in only 3% of months, mostly February 2020 and February 2009. Added to the short variance position, it removed the whole premium but not the drawdown: most short-variance losses come from vol spikes during months when the index falls less than 10%.
- **The straddle Sharpe of 1.94 is flattering.** It is sold at the VIX, which sits 4 points above ATM vol. That overstates its premium, as section 1 shows.

## 4. Backtest hygiene

| Check | Result |
|---|---|
| Same short-variance strategy started on days 0 to 9 of the cycle | monthly Sharpe from 0.08 to 0.21 (annual 0.28 to 0.74) |
| Probabilistic Sharpe vs 0 | 98.8% |
| Deflated Sharpe, 10 variants | 93.5% |
| Deflated Sharpe, 100 variants with the same dispersion | 85.6% |

Shifting the monthly roll by a few days changes the Sharpe ratio by a factor of 2.6, because it decides whether February 2020 falls inside one holding period. Reporting the best of ten start dates would overstate the strategy. The deflated Sharpe still gives the variance risk premium high odds of being real, but less than the 99% a naive test claims, and the margin shrinks quickly with the number of variants tried.

## What a trader takes away

- The VIX is a variance swap on the SPX strip. Rebuilding it is the best test of a chain pipeline: 24.44 against 24.61 here.
- Variance trades 4 to 5 points over ATM vol. Short-vol strategies must be compared at the vol they are actually sold at.
- Short volatility pays a real premium with an extreme left tail. Size it on the tail (doc 11), never on the Sharpe ratio.
- A permanent tail hedge costs about as much as the premium it protects. Hedging works better when it is conditional on the market regime, or built from spreads.
- Always report the spread of results across arbitrary choices, such as roll dates.
