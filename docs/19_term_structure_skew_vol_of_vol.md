# 19. Term structure, skew, vol of vol, asymmetric GARCH, intraday variance

Roadmap: Part 8 (remaining items). Code: `src/edlab/analytics/garch_ext.py`, `jumps.py`, `termstructure.py`, `src/edlab/vol/moments.py`, `src/edlab/data.py`. Tests: `tests/test_vol_analytics_2.py`. Experiment: `experiments/e19_vol_analytics_2.py`. New data: daily VIX9D, VIX3M, VIX6M, VVIX and CBOE SKEW, and one month of 5-minute SPX bars (Yahoo, through 18 December 2026).

## Questions

1. How often is the VIX curve inverted, and what followed inversions?
2. How do the 9-day to 6-month implied vols move together?
3. How expensive is the SPX skew, measured in deltas and in risk-neutral moments, and does the SKEW index predict crashes?
4. Do asymmetric GARCH models beat GARCH(1,1)?
5. When during the day does the S&P 500 move, and how much of its variance happens overnight?

## Tools

| Function | Content |
|---|---|
| `GJR`, `fit_gjr`, `EGARCH`, `fit_egarch` | Glosten-Jagannathan-Runkle and Nelson's EGARCH: variance filters, maximum likelihood, news-impact curves, forecasts |
| `bipower_variation`, `tripower_quarticity`, `bns_jump_test` | Barndorff-Nielsen-Shephard jump test on intraday returns |
| `intraday_profile`, `variance_split_overnight` | Variance by time of day; overnight versus trading-hours variance |
| `pca`, `episodes`, `slope_ratio` | Term-structure factors and inversion episodes |
| `bkm_moments`, `cboe_skew_index` | Bakshi-Kapadia-Madan model-free risk-neutral variance, skewness and kurtosis from a strip of OTM options; the CBOE SKEW formula 100 − 10 × skewness |
| `strike_for_forward_delta`, `delta_skew_metrics` | 25- and 10-delta strikes, risk reversals and butterflies |

## Validation

| Test | Result |
|---|---|
| GJR with γ = 0 | equals GARCH(1,1) |
| GJR and EGARCH fits on simulated series | recover the asymmetry and persistence |
| Bipower variation | equal to realized variance without jumps; the BNS test rejects with one jump of 10 standard deviations |
| PCA on a simulated level-and-slope curve | level first with same-sign loadings, slope second with opposite signs |
| BKM on a flat smile | vol σ, skewness 0, kurtosis 3; negative skewness and fat tails on a skewed smile |
| 25-delta strike | its Black forward delta is 0.25 to 10⁻⁸ |
| Mutations (asymmetry indicator, EGARCH sign, bipower constant, BKM weights, PCA ordering) | each detected |

## 1. The VIX term structure, 2011 to 2026 (4,010 days)

![Term structure, PCA and intraday profile](../results/e19_vol_analytics_2.png)

The VIX traded below the VIX3M on 92% of days (average ratio 0.89): contango is the normal state, because investors pay more for protection further out. Inversions came in 97 episodes; the longest lasted 43 days from 24 February 2020. On 14 December 2026 the curve was flat: 25.3 (9 days), 24.6 (30 days), 25.1 (3 months), 25.5 (6 months).

| VIX / VIX3M | Share of days | Next 21-day S&P 500 return | Share negative |
|---|---|---|---|
| below 0.85 (steep contango) | 30% | +0.5% | 37% |
| 0.85 to 0.95 | 50% | +0.8% | 32% |
| 0.95 to 1.00 | 12% | +1.7% | 29% |
| 1.00 to 1.10 (inverted) | 6% | +3.3% | 28% |
| above 1.10 | 2% | +2.4% | 30% |

Inversions marked panics, and panics were followed on average by rebounds. The sample is small and the windows overlap, so this is no trading rule (confidence: low on the size, moderate on the sign).

PCA of daily log changes in the four tenors:

| Factor | Variance explained | 9D | 30D | 3M | 6M |
|---|---|---|---|---|---|
| Level | **95.2%** | 0.80 | 0.49 | 0.29 | 0.20 |
| Slope | 4.2% | 0.58 | −0.47 | −0.52 | −0.43 |
| Curvature | 0.5% | −0.17 | 0.72 | −0.39 | −0.55 |

One factor moves the whole curve, and it moves the 9-day vol four times as much as the 6-month vol in log terms. This is why desks normalize vega by 1/√T or by these loadings before adding vegas across expiries (doc 08 added them raw).

## 2. Vol of vol (VVIX, 2007 to 2026)

The VVIX averaged 94 and stood at 105 on 14 December 2026. It rises with the VIX (log-change correlation 0.82, elasticity 0.19). Realized volatility of the VIX index averaged 113, above the VVIX, but this is no negative risk premium: the VVIX prices options on VIX futures, and futures move far less than the mean-reverting spot index. The usable comparison needs VIX futures data.

## 3. Skew

| Expiry | ATM vol | 25Δ RR | 25Δ BF | 10Δ RR | 10Δ BF | BKM skewness | BKM kurtosis | SKEW equivalent |
|---|---|---|---|---|---|---|---|---|
| Jan 2027 | 20.1% | −7.2 | +0.65 | −15.4 | +3.0 | −3.70 | 34 | 137.0 |
| Mar 2027 | 19.5% | −7.8 | +0.66 | −16.3 | +3.3 | −3.49 | 25 | 134.9 |
| Jun 2027 | 19.5% | −7.8 | +0.56 | −16.5 | +3.3 | −3.29 | 20 | 132.9 |
| Dec 2027 | 19.5% | −7.7 | +0.32 | −15.6 | +2.7 | −2.55 | 12 | 125.5 |

Vol points. The CBOE SKEW closed at 143.6 on 14 December. The BKM equivalent from our 32-day slice is 137, within 7 points: the CBOE interpolates two expiries to exactly 30 days and truncates the strip differently, and SKEW is very sensitive to the far put wing. In delta terms the skew is flat across maturities (25-delta risk reversal about −7.5 points at every expiry); in log-moneyness it decays with maturity, as doc 16 measured.

The market's implied skewness (average SKEW of 128 means −2.8) is far more negative than the realized skewness of 21-day S&P 500 log returns over 2004 to 2026 (−1.7): investors pay a skew premium on top of the variance premium. The SKEW index does not predict crashes: the S&P 500 fell more than 5% within 21 trading days after 7.1% of days in the top SKEW quintile, against 10.1% in the bottom quintile and 8.5% overall.

## 4. Asymmetric GARCH on the S&P 500, 2004 to 2026

| Model | Parameters | Log-likelihood | AIC | Out-of-sample 21-day vol MAE | Bias |
|---|---|---|---|---|---|
| GARCH(1,1) | α 0.126, β 0.849 | 18,949 | −37,892 | 5.48 pts | +1.03 |
| GJR | α 0.000, γ 0.186, β 0.878 | 19,061 | −38,115 | 5.28 | +0.48 |
| EGARCH | α 0.166, γ −0.146, β 0.969 | **19,065** | **−38,122** | **4.95** | **+0.02** |

In the GJR fit, α is zero: the whole ARCH effect comes from down days. Starting from 1% daily vol, a −3% day lifts next-day vol to 25.5% annualized, a +3% day to 15.1%. Leverage enters the variance equation, not only the spot-vol correlation of doc 09. EGARCH wins on likelihood, AIC and forecasts, with almost no bias.

## 5. Intraday and overnight variance

Over 20 full sessions (19 November to 18 December 2026, 5-minute bars):

- The first 30 minutes carry 16.5% of intraday variance, against 7.7% if variance were uniform; the last 30 minutes 8.9%. Variance is U-shaped across the day, highest at the open.
- The BNS test flags a jump on 4 of 20 days at the 5% level (1 expected by chance); jumps account for 8% of intraday variance on average.
- Over 2004 to 2026, the overnight gap (close to next open) carries only 13% of daily variance, for about 17.5 of 24 hours. In variance-clock terms, a weekend or a night is worth a small fraction of a trading day. This is the measurement behind business-day vol conventions (Part 0, next).

## What a trader takes away

- One factor drives the vol curve, and it hits the front hardest. Sum vegas only after weighting them by how each tenor actually moves.
- The skew is constant in delta terms across maturities: about −7.5 points for the 25-delta risk reversal on the SPX.
- Implied skewness exceeds realized skewness: selling crash protection earns a skew premium on top of the variance premium. The SKEW index does not time crashes.
- Volatility reacts to falls, not to rises. Asymmetric GARCH is the minimum for forecasting.
- Most of the day's risk arrives at the open and while the market is trading. Nights and weekends count for little in the variance clock.
