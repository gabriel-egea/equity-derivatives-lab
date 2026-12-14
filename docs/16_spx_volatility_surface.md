# 16. The SPX volatility surface: four expiries, spot-free dividends, SSVI, arbitrage checks, skew power law, joint Heston

Roadmap: Parts 7, 8 and 9 (surface items). Code: `src/edlab/market/chain.py`, `src/edlab/vol/ssvi.py`. Tests: `tests/test_surface.py`. Experiment: `experiments/e16_spx_surface.py`. Data: Yahoo SPX chains of 14 December 2026 for 15 January, 19 March, 17 June and 17 December 2027 (monthly AM-settled SPX contracts only).

## Questions

1. What do four expiries say about rates, dividends and volatility term structure?
2. Is a per-expiry SVI fit free of arbitrage across strikes and across maturities?
3. Does one arbitrage-free SSVI fit the whole surface?
4. How does the at-the-money skew decay with maturity, and what does that say about volatility dynamics?
5. Once several expiries are available, does Heston identify its parameters?

## Method

`build_slice` reads one chain, regresses C − P on K to get the forward and the discount factor of that expiry (robust weighted fit from doc 02), keeps the out-of-the-money option at each strike, and inverts bid, ask and mid implied vols. `forward_carry_between` compares two slices: the ratio of forwards and the ratio of discount factors give the forward rate and the forward dividend yield between the two dates **without using the spot**, so the stale-spot problem of doc 02 disappears.

`SSVI` is Gatheral and Jacquier's surface: w(k, θ_t) = θ_t/2 · (1 + ρφk + √((φk + ρ)² + 1 − ρ²)) with φ(θ) = η/(θ^γ(1 + θ)^{1−γ}). θ_t is the ATM total variance read from each slice; ρ, η and γ are shared by all expiries. The surface is free of calendar arbitrage when θ_t rises and θφ(θ) is non-decreasing, and free of butterfly arbitrage when θφ(1 + |ρ|) < 4 and θφ²(1 + |ρ|) ≤ 4; the fit penalizes any violation.

## Validation

| Test | Result |
|---|---|
| Synthetic chain with known forward, rate and smile | forward to 0.05, rate to 0.2 bp, vols to 10⁻⁴, OTM selection correct |
| Two synthetic expiries | forward rate and dividend yield recovered to 1 bp |
| SSVI | w(0, θ) = θ; put skew for ρ < 0; total variance increasing in θ at every k; Durrleman g > 0 on k ∈ [−2, 2]; violations detected |
| SSVI fit on an exact SSVI surface | ρ, η, γ recovered to 10⁻³ |
| Mutations (sign of ρ, butterfly check, calendar check, OTM side, dividend sign) | each detected |

## 1. Term structure (14 December 2026)

| Expiry | Years | Forward | Rate implied by parity | ATM vol | Median bid-ask |
|---|---|---|---|---|---|
| 15 Jan 2027 | 0.09 | 7,037.0 | 4.56% | 20.3% | 0.22 pt |
| 19 Mar 2027 | 0.26 | 7,076.1 | 4.78% | 19.6% | 0.14 pt |
| 17 Jun 2027 | 0.51 | 7,151.2 | 5.03% | 19.8% | 0.10 pt |
| 17 Dec 2027 | 1.01 | 7,298.2 | 5.12% | 19.7% | 0.08 pt |

Spot-free forward carry between expiries:

| Period | Forward rate | Forward dividend yield |
|---|---|---|
| Jan to Mar 2027 | 4.90% | **1.69%** |
| Mar to Jun 2027 | 5.29% | 1.01% |
| Jun to Dec 2027 | 5.20% | 1.14% |

The dividend yield implied by option prices alone is 1.0 to 1.7%, higher in the first quarter. This is the measurement doc 02 could not make cleanly with an asynchronous spot. The parity rates sit 65 to 120 bp above the 3.91% SOFR reference, the same gap seen in the box spreads of doc 10. Part of it is the usual premium of SPX boxes over Treasury rates; how much comes from Yahoo's quote timing cannot be told from these data (confidence: moderate).

## 2. Per-expiry SVI: good fits, arbitrageable surface

| Expiry | RMSE (vol pts) | Inside bid-ask | Min Durrleman g on k ∈ [−1.5, 1.5] | ATM skew dσ/dk |
|---|---|---|---|---|
| Jan 2027 | 0.53 | 32% | −0.15 | −0.89 |
| Mar 2027 | 0.25 | 31% | −1.11 | −0.59 |
| Jun 2027 | 0.20 | 19% | −1.44 | −0.44 |
| Dec 2027 | 0.09 | 27% | −2.11 | −0.32 |

Calendar check (total variance must rise with maturity at every log-moneyness): Jan to Mar passes, **Mar to Jun fails** (Jun total variance below Mar by 0.096 at k = 0.70), Jun to Dec passes.

Every slice fits its quotes well, and every slice is arbitrageable once extrapolated: negative densities in the wings, and a calendar arbitrage in the far right wing between March and June. Five free parameters per slice extrapolate badly, which confirms the correction to doc 04.

## 3. One SSVI for the whole surface

![SPX surface](../results/e16_spx_surface.png)

ρ = −0.70, η = 1.17, γ = 0.46: free of butterfly and calendar arbitrage by construction (θφ(1 + |ρ|) peaks at 0.34 and θφ²(1 + |ρ|) at 1.75, both below 4).

| Expiry | SSVI RMSE | SVI RMSE | SSVI inside bid-ask |
|---|---|---|---|
| Jan 2027 | 2.46 | 0.53 | 20% |
| Mar 2027 | 0.73 | 0.25 | 34% |
| Jun 2027 | 0.61 | 0.20 | 16% |
| Dec 2027 | 0.35 | 0.09 | 17% |

Three shared parameters cost accuracy, mostly at one month, where the skew is too steep for SSVI's power-law φ. That is the trade: SVI fits each slice better but cannot be used to extrapolate; SSVI is safe everywhere but too rigid at the short end. Desks use extended SSVI (ρ depending on θ) or SSVI as a prior with slice-wise corrections; both are on the roadmap.

## 4. The ATM skew follows a power law

| Maturity | 0.09 y | 0.26 y | 0.51 y | 1.01 y |
|---|---|---|---|---|
| \|dσ/dk\| at the money (SVI) | 0.89 | 0.59 | 0.44 | 0.32 |

A log-log fit gives skew ∝ T^(−0.42) on four expiries. In classical stochastic volatility models (Heston), the ATM skew flattens to a constant for short maturities; it cannot explode like T^(−0.4). Rough volatility models predict skew ∝ T^(H − ½). The fitted slope implies H ≈ 0.08, close to the H ≈ 0.1 that Gatheral, Jaisson and Rosenbaum (2018) estimated from realized volatility. Four points are a small sample (confidence: moderate on the exact exponent, high on the steep decay).

## 5. Heston and Bates calibrated to all four expiries at once

| Model | Parameters | Jan RMSE | Mar | Jun | Dec |
|---|---|---|---|---|---|
| Heston | κ 4.27, θ 0.060, ξ 1.44, ρ −0.77, v₀ 0.053 (Feller ratio 0.25) | **4.16** | 0.72 | 0.54 | 0.29 |
| Bates | κ 3.28, θ 0.058, ξ 1.51, ρ −0.81, v₀ 0.047, λ 5.0, μ_J −3.3%, σ_J 1% | 3.83 | 0.51 | 0.39 | 0.28 |

With four expiries, Heston's parameters are no longer pinned to their bounds (doc 13 had κ = 20 on one slice). But the model cannot fit the one-month skew and the one-year skew together: the January error is 4 vol points. This is the power law of section 4 seen from the model side: Heston's skew term structure is too flat at the short end. Bates helps a little, with its jump parameters at their bounds (λ = 5, σ_J = 1%): many small jumps standing in for missing short-dated skew. Rough volatility exists to fix exactly this failure.

## What a trader takes away

- Implied dividends and funding come from two expiries, without the spot.
- Fit each slice for quoting, but check arbitrage across strikes and maturities, on the whole axis.
- SSVI gives a safe surface; the price is a worse fit at the short end.
- The SPX skew decays like T^(−0.4). Classical stochastic volatility cannot match it at both ends, which is the empirical case for rough volatility.
