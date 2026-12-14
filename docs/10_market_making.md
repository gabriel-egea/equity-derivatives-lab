# 10. Market making: inventory, adverse selection, an SPX option desk, box spreads and pin risk

Roadmap: Part 12. Code: `src/edlab/marketmaking/quoting.py`, `src/edlab/marketmaking/simulation.py`. Tests: `tests/test_marketmaking.py`. Experiment: `experiments/e10_market_making.py`.

## Questions

1. How should a market maker move its quotes when it accumulates inventory?
2. How wide must quotes be when some clients know more than the dealer?
3. What does an SPX option market-making desk earn, and where does it lose, on twenty years of real moves?
4. What rate do SPX box spreads imply, and is it consistent with no arbitrage?
5. Why do dealers fear expiries where the index closes on a big strike?

## Tools

| Function | Content |
|---|---|
| `avellaneda_stoikov`, `glft` | Inventory-aware quotes: reservation price s − qγσ²τ and optimal spread; the Guéant-Lehalle-Fernandez-Tapia asymptotic quotes |
| `simulate_avellaneda_stoikov` | The original 2008 experiment with Poisson fills of intensity A·e^(−κδ) |
| `glosten_milgrom`, `glosten_milgrom_path` | Bid and ask as conditional expectations given a buy or a sell; Bayesian learning from order flow |
| `simulate_informed_flow`, `informed_flow_expected_pnl` | Spread capture vs losses to informed traders, simulated and in closed form; markouts |
| `microprice`, `order_imbalance` | Order book basics |
| `option_quote`, `simulate_option_market_maker` | Option quotes from theoretical value ± vega·width, shifted against vega inventory; a full desk simulator with delta auto-hedging and a P&L split between edge and inventory |
| `box_rates` | Lending and borrowing rates implied by every box spread on a chain, at bid and ask |
| `american_call_early_exercise_before_dividend` | Exercise just before the ex-date when D > K(1 − e^(−rτ)) |
| `pin_risk` | Weekend P&L of a dealer short calls at the strike when it does not know how many will be exercised |

## Validation

| Test | Result |
|---|---|
| Avellaneda-Stoikov paper (γ = 0.1, κ = 1.5, A = 140, σ = 2) | mean P&L 65.1 vs 65 in the paper, std 6.5 vs 6.6; symmetric 68.7 / 12.1 vs 68 / 13.4 |
| Reservation price | moves against inventory, spread unchanged |
| Glosten-Milgrom | no informed traders: bid = ask = 100; 30% informed: ask 103 = 90 + 20 × 0.65; spread shrinks below 5% of its initial size after 200 trades |
| Informed-flow simulation vs closed form | within 0.01 at every width |
| Box rates on arbitrage-free quotes | lending rate below the true rate, borrowing rate above, gap = 4 half-spreads |
| Option desk | edge never negative; inventory skewing cuts the average vega inventory by more than 20% |
| Mutations (reservation sign, Glosten-Milgrom probabilities, markout sign, pin hedge) | each detected |

## 1. Inventory control (Avellaneda-Stoikov)

| Strategy | Mean P&L | P&L std | Final inventory std |
|---|---|---|---|
| Quotes around the mid | 68.7 | 12.1 | 8.5 |
| Quotes around the reservation price | 65.1 | **6.5** | **2.9** |

Skewing quotes against inventory gives up 5% of the profit and halves the risk.

## 2. Adverse selection

A trader who knows the next move (±1) arrives 20% of the time; the others accept a half-spread below a random reservation of mean 0.5.

![Width and desk P&L](../results/e10_market_making.png)

Below a half-spread of 0.35 the dealer loses money on average: what it captures from noise traders does not pay for what informed traders take. The best half-spread is 1.0, the size of the informed move, where informed traders stop trading. Glosten-Milgrom gives the same lesson dynamically: starting at 97/103, the spread falls below 1 point after 18 trades as each fill reveals information.

## 3. An SPX option desk on real 2004 to 2026 moves

Every day, 20 client requests arrive on one-month options between 90% and 105% of spot; clients buy puts 60% of the time. The desk quotes theoretical value (VIX level plus the one-month skew from doc 09) ± 0.5 vol point times vega, sizes 10 contracts, hedges delta at each close and marks the book with the real next-day index and VIX.

| | No inventory skew | Skew 0.5 pt per $10k vega | Skew 1 pt per $10k vega |
|---|---|---|---|
| Total P&L | $70.6M | $68.0M | $66.4M |
| of which edge (spread captured) | $47.9M | $48.0M | $48.0M |
| of which inventory | +$22.7M | +$20.0M | +$18.4M |
| Daily P&L std | $53,800 | $47,900 | $43,200 |
| Sharpe ratio | 3.6 | 3.9 | **4.2** |
| Average vega inventory | −$5,800 per vol pt | −$4,700 | −$3,900 |
| Maximum drawdown | $3.7M | $2.9M | **$2.5M** |
| Worst day | 3 Apr 2025: −$1.40M | −$1.36M | −$1.23M |

Client demand for puts leaves the desk structurally short volatility. The inventory P&L is positive on average (the variance risk premium of doc 07 accrues to whoever sells the puts), and the worst days are the volatility shocks: April 2025 tariffs, March 2020, February 2018. Skewing quotes against the vega inventory gives up 6% of the profit but raises the Sharpe ratio from 3.6 to 4.2 and cuts the drawdown by a third. The simulation ignores hedging costs, so the Sharpe ratios are an upper bound.

## 4. SPX box spreads, March 2027

Keeping the 87 strikes with clean quotes consistent with put-call parity, and boxes at least 1,000 points wide:

| | Rate |
|---|---|
| Best lending rate (buy a box at the ask) | 4.79% (5475/7920) |
| Best borrowing rate (sell a box at the bid) | 5.35% (5450/7670) |
| SOFR | 3.91% |

Lending at 4.79% stays below borrowing at 5.35%, so the quotes admit no box arbitrage. The mid, about 5.1%, sits 90 to 140 bp above SOFR. That gap looks too large for a real funding spread: SPX boxes usually trade a few tens of basis points over SOFR. Stale deep in-the-money quotes on Yahoo probably explain part of it, and only synchronous exchange data could settle the question (confidence: moderate). An unfiltered scan gave absurd rates (+508% and −220%), traced to deep in-the-money calls last traded in August.

## 5. Pin risk (100 SPX calls struck at 7000, after-hours vol 0.4%, weekend vol 1.2%, $100 multiplier)

| Close above the strike | P&L std | 1% worst case | Contracts assigned on average |
|---|---|---|---|
| 0% | **$566,000** | **−$1.92M** | 50 |
| 0.2% | $428,000 | −$1.57M | 68 |
| 0.5% | $242,000 | −$1.01M | 87 |
| 1% | $58,000 | −$79,000 | 99 |
| 2% | $500 | 0 | 100 |

At the strike, the dealer does not know whether it will be short 0 or 100 contracts' worth of index over the weekend: a perfectly hedged position becomes a coin flip on $70M of notional. Desks close or roll positions at strikes near the spot before expiry for this reason.

## What a trader takes away

- Spread pays for two things: the risk of holding inventory, and losses to better-informed clients. The quote has to cover both.
- An index option desk earns edge from flow and the variance risk premium from being short puts. Its tail risk sits on the volatility-shock days.
- Skewing quotes to offload inventory is cheap insurance.
- Read box rates only from clean quotes. Bad data shows up as fake arbitrage.
