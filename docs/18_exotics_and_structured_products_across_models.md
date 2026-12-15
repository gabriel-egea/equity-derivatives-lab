# 18. Exotics and structured products on the SPX surface, under four models

Roadmap: Parts 14 and 15. Code: `src/edlab/exotics/models.py` (SSVI surface with Dupire local vol; Black, local vol, Heston and Bates path simulators), `src/edlab/exotics/products.py` (payoffs and parameter solving). Tests: `tests/test_exotics_mc.py`. Experiment: `experiments/e18_exotics_structured.py`.

## Questions

1. Four models are fitted to the same SPX surface. How far apart are their prices for barriers, forward-starts and cliquets?
2. What coupon can a bank pay on a one-year SPX autocallable or barrier reverse convertible, and what participation on a capital-protected note, and how much does that depend on the model?
3. Which market moves does the issuer of an autocallable fear?

## Setup (14 December 2026)

Spot 6,988.5, one-year rate 5.12% (from parity, doc 16), dividend yield 0.82% (from the December forward), ATM 1-year vol 19.65%. Every product runs to 17 December 2027 on a daily grid, 60,000 paths.

| Model | Calibration | 1-year vanilla error vs the market surface (vol pts): 80% / 100% / 110% |
|---|---|---|
| Black, flat 1-year ATM vol | ATM only | −8.70 / −1.66 / +1.68 |
| Local vol from the SSVI surface (Dupire in total variance) | the whole arbitrage-free surface | **−0.04 / −0.03 / −0.01** |
| Heston, joint fit to four expiries (doc 16) | 5 parameters | −0.56 / −0.16 / +0.18 |
| Bates, joint fit | 8 parameters | −0.44 / −0.53 / +0.06 |

Local vol reproduces the market by construction. Heston and Bates match the 1-year smile to about half a vol point, so the three smile models agree on vanillas but differ in their dynamics.

Products: a funding spread of 50 bp is added to the issuer's discounting, and structured notes are solved so that their value is 98% of par, leaving the bank 2% of margin.

## Validation

| Test | Result |
|---|---|
| Black engine | vanilla and forward-start call match closed forms within 4 s.e. |
| Daily-monitored barrier and one-touch | match closed forms with the Broadie-Glasserman-Kou shift |
| Flat SSVI | local vol constant at the implied vol |
| Skewed SSVI | local vol decreasing in spot; local vol Monte Carlo reprices 80%, 100% and 115% calls |
| Bates simulator (QE + lognormal jumps) | matches COS prices |
| Autocall, reverse convertible, protected note, cliquet | exact cashflows on hand-built paths (call dates, memory coupons, capital loss, cap) |
| Mutations (Dupire denominator, jump compensator, Itô term, memory coupon, knock-in condition, barrier monitoring) | each detected |

## Results

![Model dispersion](../results/e18_exotics_structured.png)

| Product | Black | Local vol | Heston | Bates | Spread across models |
|---|---|---|---|---|---|
| Down-and-out put 100%/80% (% of spot) | 1.85 | 0.62 | 0.50 | 0.62 | **3.7x** |
| One-touch at 80% (% of payout) | 19.7 | 26.7 | 27.5 | 25.8 | 1.4x |
| Forward-start ATM call, June to December 2027 (% of spot) | 6.39 | 6.90 | 6.47 | 6.44 | 8% |
| Cliquet: 12 monthly returns capped at 2%, floored at 0 overall (% of notional) | 0.66 | 1.56 | 3.40 | 2.98 | **5.2x** |
| Autocallable, quarterly calls at 100%, 60% protection: coupon p.a. at 98% | 3.8% | **9.1%** | 7.1% | 7.8% | 2.4x |
| Autocall expected life | 0.53 y | 0.44 y | 0.44 y | 0.44 y | |
| Probability of capital loss | 0.4% | 4.0% | 2.9% | 3.1% | |
| Barrier reverse convertible, 60% knock-in: coupon p.a. at 98% | 3.9% | 7.4% | 7.4% | 7.5% | 1.9x |
| Probability of knock-in | 0.7% | 9.5% | 9.5% | 9.4% | |
| Capital-protected note: participation at 98% | 35.5% | 33.4% | 33.6% | 34.0% | 6% |

1. **Flat vol is the wrong tool for anything with a downside barrier.** Black puts a 0.7% probability on a 40% fall within a year; the three smile models agree on about 9.5%. The investor in a 60% barrier reverse convertible is selling that crash insurance: priced with the smile, it is worth a 7.4% coupon instead of 3.9%.
2. **Barrier products separate the smile models less than path-dependent volatility products.** On the knock-in probability, the three smile models agree to 0.1 point because it is mostly a question of the left wing they all fit. On the cliquet, a sum of capped monthly returns, they disagree by a factor of 2.2 (local vol 1.56%, Heston 3.40%): its value depends on the forward smile and on the volatility of volatility, and local vol, which flattens the forward smile, prices it lowest. A cliquet desk must choose its model and hold a reserve against the others.
3. **The autocall coupon spread between local vol (9.1%) and Heston (7.1%) is 2 points a year,** on a product where the bank's whole margin is 2% up front. Desks book these with local stochastic volatility models that fit vanillas exactly while controlling the dynamics. The gap here is the size of the model reserve they would hold.
4. **The capital-protected note is the most model-robust:** it is a bond plus a one-year call, so it depends almost only on the 1-year ATM vol and rates, and the models agree within 2 points of participation.

## What the issuer of the autocallable is exposed to (Black, coupon fixed)

| Market move | Change in the note's value (% of notional) |
|---|---|
| Vol +1 point | −0.08% |
| Dividend yield +0.5% | −0.04% |
| Rates +0.5% | −0.21% |

The investor is short volatility and short dividends; the issuer is long both. Desks resell the dividend exposure (dividend futures and swaps) and the long vega (to volatility sellers). Across all banks, structured-product issuance leaves the street long volatility and long dividends, which is why long-dated index vol and dividend futures tend to cheapen in years of heavy autocall issuance.

## What a trader takes away

- Calibrating to vanillas fixes today's smile, not the dynamics. Exotics that depend on the forward smile or on volatility of volatility carry model risk that only a model reserve covers.
- A 60% barrier is not "remote" under the market's skew: about one chance in ten within a year in December 2026.
- Coupons on structured products are the price of the options the investor sells: the skew, the forward smile and the dividends.
