# 11. Trading intuition: Kelly sizing, learning from flow, the winner's curse

Roadmap: Part 16. Code: `src/edlab/intuition/kelly.py`, `src/edlab/intuition/games.py`. Tests: `tests/test_intuition.py`. Experiment: `experiments/e11_trading_intuition.py`.

## Questions

1. How much should a trader bet on an edge, and what happens when the bet is too big?
2. Applied to real strategies (S&P 500 and short delta-hedged straddles, 2004 to 2026), what leverage does Kelly suggest, and what drawdowns come with it?
3. In a market-making game, how fast does a dealer learn a hidden value from fills, and what width maximizes profit?
4. How much does the winner of a competitive auction overpay?

## Tools

| Function | Content |
|---|---|
| `kelly_binary`, `kelly_continuous`, `kelly_empirical` | Kelly fraction for a binary bet, for μ/σ², and the exact log-optimal fraction on any empirical distribution |
| `growth_rate`, `simulate_wealth`, `path_stats` | Expected log growth, simulated wealth paths (terminal, worst drawdown, lowest point), stats along a real return series |
| `GridPosterior`, `market_making_game` | Bayesian updating on a grid; a dealer quoting an unknown value to counterparties with noisy signals, updating on buys, sells and no-trades |
| `winners_curse`, `expected_max_normal` | Common-value auction, overpayment of the winner, required bid shading |

## Validation

| Test | Result |
|---|---|
| Kelly 55% coin at even odds | 10% of wealth; growth peaks there and is zero near 20% |
| Empirical Kelly | equals the binary formula and μ/σ² on Gaussian returns |
| Probability of ever falling below half of the start | 50% at full Kelly, 12.5% at half Kelly (theory x^(2/c−1)), above 90% at 3x Kelly |
| Grid posterior | reproduces the conjugate normal update exactly |
| Market-making game | quotes converge to the hidden value |
| E[max of n normals] | 1/√π for n = 2, 1.5388 for n = 10 |
| Winner's curse | simulated overpayment equals σ·E[max]; shading by that amount removes it |
| Mutations (Kelly formula, Bayes likelihood direction, order-statistic density) | each detected |

## 1. Over-betting (55% coin, even odds, 1,000 bets, 5,000 paths)

| Bet size | Median wealth | Ends below start | Falls below half of start | Median worst drawdown |
|---|---|---|---|---|
| ¼ Kelly (2.5%) | 8.9x | 0.4% | 0.8% | 36% |
| ½ Kelly (5%) | 42.6x | 0.9% | 10.8% | 61% |
| **Kelly (10%)** | **150x** | 5.9% | 47.9% | 90% |
| 1.5x Kelly | 41.9x | 21.3% | 75.6% | 98% |
| 2x Kelly | 0.87x | 51.2% | 91.9% | 99.9% |
| 3x Kelly | 0.0000001x | 96.2% | 99.6% | 100% |

Half Kelly keeps 75% of the growth rate (42.6x vs 150x here, over 1,000 bets) and cuts the chance of losing half the stake from 48% to 11%. Twice Kelly has the same growth as betting nothing. The mean wealth keeps rising with the bet size while the median collapses, so maximizing expected profit and maximizing growth give opposite advice.

![Kelly](../results/e11_trading_intuition.png)

## 2. Real strategies, monthly, 2004 to 2026 (274 months)

| | S&P 500 | Short 1-month ATM straddle, delta hedged daily |
|---|---|---|
| Mean / std per month | 0.79% / 4.41% | 0.79% / 1.41% of notional |
| Worst month | −18.2% (Feb 2020) | −9.3% (Sep 2008) |
| Kelly from μ/σ² | 4.1x | **39.9x** |
| Exact (tail-aware) Kelly | 3.3x | **10.1x** |
| Leverage that would have been wiped out | 5.5x | 10.8x |
| Full Kelly: growth / worst drawdown | 18.9% a year / 96% | huge / 98% |
| Half Kelly: growth / worst drawdown | 13.3% / 76% | huge / 67% |
| Quarter Kelly: growth / worst drawdown | 7.3% / 49% | 25.9% / 39% |

The mean-variance formula sizes the straddle seller at 40 times notional; one month, September 2008, wipes out any leverage above 10.8. The straddle's returns have a thin standard deviation and a fat left tail, so μ/σ² is meaningless for short-volatility strategies: sizing must come from the tail. Out of sample, the Kelly leverage estimated on 2004 to mid-2015 (9.7x) led to a 76% drawdown afterwards at full size and 41% at half size. Caveats: the straddle is sold at the VIX level with no trading costs, which overstates its returns; the growth figures are optimistic, the tail lesson is not.

## 3. Market-making game (hidden value 130, prior 100 ± 20, counterparties' signal noise 10, 40 rounds, 200 games)

| Half-width | Error after 5 / 20 / 40 rounds | Fill rate | Dealer P&L after 40 rounds |
|---|---|---|---|
| 1 | 5.3 / 2.4 / 1.5 | 93% | **−48** |
| 3 | 5.2 / 2.1 / 1.5 | 79% | +17 |
| **8** | 4.5 / 2.1 / 1.4 | 47% | **+85** |
| 15 | 4.9 / 2.4 / 1.7 | 18% | +61 |

The dealer learns almost as fast with wide quotes as with tight ones, because a missing trade is also information: the value probably lies inside the quotes. Tight quotes hand money to counterparties who know more than the prior; very wide quotes trade too rarely. The best width is about 0.8 signal standard deviations.

## 4. Winner's curse (signals with noise 5 around a common value)

| Bidders | Winner's average loss bidding its signal | Required shading |
|---|---|---|
| 2 | 2.8 | 2.8 |
| 5 | 5.8 | 5.8 |
| 10 | 7.7 | 7.7 |
| 30 | 10.2 | 10.2 |

The more competitors, the more a trade that "wins" against them is bad news. Being the best price on a block request from many dealers means the dealer probably mispriced it.

## What a trader takes away

- Bet half Kelly or less. Estimate the edge from the tail of the distribution, not from its variance.
- A fill is information, and so is a missing fill. Quote wide enough to make informed flow pay for itself.
- Winning a competitive auction is evidence of overpaying, so shade the bid by the expected maximum error.
