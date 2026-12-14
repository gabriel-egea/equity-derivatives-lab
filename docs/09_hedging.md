# 09. Hedging: discrete error, costs, gamma scalping, smile delta and gap risk

Roadmap: Part 11. Code: `src/edlab/hedging/dynamic.py`. Tests: `tests/test_hedging.py`. Experiment: `experiments/e09_hedging.py`.

## Questions

1. How much risk is left when an option is delta-hedged once a day instead of continuously?
2. With transaction costs, how often should a trader rebalance?
3. Did buying S&P 500 straddles and scalping their gamma make money over 2004 to 2026?
4. Should a trader hedge with the Black-Scholes delta when the smile moves with the spot?
5. What does a delta or delta-gamma hedge leave open when the market gaps?

## Tools

`hedge_paths` simulates a self-financing hedge of a long or short call, put or straddle along any set of price paths (simulated or real): cash accrues at the rate, the stock pays its dividend yield, trades pay a proportional half-spread, and rebalancing is either on a time grid or inside a no-trade band (fixed width or Whalley-Wilmott). Around it: `derman_kamal_std`, `leland_vol`, `whalley_wilmott_halfwidth`, `vol_mismatch_pnl_density`, `smile_adjusted_delta`, `optimize_hedge` (least squares on Greeks with a cost penalty) and `gamma_scalp`.

## Validation

| Test | Result |
|---|---|
| Zero-vol world | hedge P&L exactly zero |
| Error vs rebalancing count | halves when the count is multiplied by 4 (1/√N) |
| Derman-Kamal √(π/4)·σ·vega/√N | within 8% of 6,000 simulated paths |
| Hedge at realized vol, option sold at implied | locks in C(σ_i) − C(σ_r), dispersion at the discretization floor |
| Hedge at implied vol | same mean, more than twice the dispersion (path-dependent gamma P&L) |
| Put with rates and dividends | unbiased |
| Leland vol with 20 bp round-trip cost | removes the rebalancing-cost drift; only entry and exit costs remain |
| Whalley-Wilmott band | under 60% of the time-based cost with comparable risk |
| Band of zero width | identical to continuous rebalancing |
| Greek optimizer | exact neutralization when feasible, smaller positions when trading costs are penalized |
| Gamma scalp on simulated months | sign follows realized vs implied, P&L matches ½ΣΓS²(r² − σ²Δt) |
| Mutations (band removed, √(π/4) → √(π/2), costs not charged, sign of the vol-mismatch P&L) | each detected |

## 1. Discrete hedging error (3-month ATM SPX option, σ = 19.5%)

| Rebalancing | Simulated P&L std, % of premium | Derman-Kamal |
|---|---|---|
| every 2 weeks | 33.7% | 36.2% |
| weekly | 23.7% | 24.6% |
| **daily** | **11.0%** | 11.2% |
| 4 times a day | 5.4% | 5.6% |
| every 30 minutes | 2.8% | 2.8% |

A daily hedge leaves about 11% of the premium as noise even when the model is right. Halving that noise requires four times as many trades.

## 2. Cost versus risk (single stock, 10 bp half-spread, 3-month ATM call)

![Frontier and gamma scalping](../results/e09_hedging.png)

Hedging every step costs 15% of the premium for 7.7% risk; hedging once a quarter costs 3.9% for 40% risk. The Whalley-Wilmott band sits below the time-based curve: at about 9% risk it costs 7.5% of the premium against 11.5% for a time grid. The band trades only when the hedge drifts far enough to matter, which is when gamma is large.

## 3. Gamma scalping the S&P 500, 2004 to 2026

Each month (21 trading days, 274 months), buy a one-month at-the-money straddle at the VIX level and delta-hedge it at every close.

| Statistic | Value |
|---|---|
| Mean P&L | **−19.2% of premium** per month |
| Median | −24.0% |
| Profitable months | 18% |
| Mean implied (VIX) / realized | 18.8% / 15.4% |
| Correlation of P&L with realized − implied | 0.73 |
| Correlation with ½ΣΓS²(r² − σ²Δt) | 0.99 |

Best months: January 2018 (+207%, bought at 9.5 vol, realized 19.4), September 2008 (+168%, bought at 24, realized 55). Worst: August 2016 (−78%, bought at 11.5, realized 4.6). The long-gamma trader is paid exactly the gap between realized and implied variance, weighted by dollar gamma; over two decades that gap was negative 82% of the time. This is the variance risk premium of doc 07, seen from the trader's P&L. Caveat: the VIX includes the put skew, so it sits a little above at-the-money implied vol; buying at the true ATM vol would shrink, without reversing, the average loss.

## 4. Smile-adjusted delta

From the March 2027 SVI, the at-the-money skew is −0.58 vol per unit of log-moneyness, −1.03 for one month with the square-root-of-time rule. A regression of daily VIX changes on S&P 500 log returns gives −1.30: a 1% fall lifts implied vol by 1.3 points. The skew stickiness ratio is 1.26, between sticky strike (1) and the 1.5 often quoted for index options. A fixed-strike vol therefore falls by 0.27 points for each 1% rally, which lowers the right delta of a one-month ATM call from 0.512 to **0.481**. Out of sample (2015 to 2026, 2,877 days, model "VIX level plus constant skew"), the minimum-variance delta cuts the variance of daily hedge errors by 6.4%. Hull and White (2017) report larger reductions on real option prices; this experiment has no historical option chains, so the smile dynamics are partly modelled.

## 5. Gap risk (short 100 one-month ATM SPX puts, σ = 20%)

| Scenario | Delta hedged, % of premium | Delta-gamma hedged with 3-month 95% puts |
|---|---|---|
| −3% overnight | −13% | +1% |
| −5% | −36% | +5% |
| −10% | −125% | +47% |
| −20% | −344% | +319% |
| 16 Mar 2020 open (−7.5%, VIX +24.9) | −157% | +339% |
| 5 Aug 2024 open (−3.7%, VIX +15.2) | −86% | +189% |

A delta hedge loses a full premium on a 10% gap. The gamma hedge fixes the small moves but leaves two exposures: higher-order convexity (the hedge put has more convexity far from the money), and vega, because three-month options carry more vega per unit of gamma than one-month options. The gamma-hedged book is therefore long volatility and gains on crash days. That suits a dealer, but it is a different risk position, and it would lose if implied vol collapsed.

## What a trader takes away

- Daily delta hedging still leaves about 11% of the premium as noise, even with a perfect model.
- Rebalancing on a band beats rebalancing on a clock.
- Being long gamma at implied vol lost money in four months out of five over 2004 to 2026. Gamma scalping pays only when realized vol beats implied.
- Index skew moves with the spot, so the Black-Scholes delta of an index call is too high.
- A gamma hedge with longer-dated options also changes the book's vega.
