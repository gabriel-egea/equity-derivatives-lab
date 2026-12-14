# 07. Realized volatility, forecasting and the variance risk premium

Roadmap: Part 8 (volatility analytics). Code: `src/edlab/analytics/realized.py`. Tests: `tests/test_realized.py`. Experiment: `experiments/e07_spx_vol_analytics.py`.

## Questions

1. Which realized volatility estimator should a trader use on daily data?
2. Is implied volatility (the VIX) a good forecast of what the S&P 500 then realizes?
3. How large, how stable and how dangerous is the variance risk premium?
4. Where does volatility stand on 14 December 2026?

## Methods

**Estimators** (all annualized with 252 days):

| Estimator | Uses | Daily variance |
|---|---|---|
| Close-to-close | closes | r² |
| Parkinson | high, low | ln(H/L)² / (4 ln 2) |
| Garman-Klass | open, high, low, close | ½ ln(H/L)² − (2 ln 2 − 1) ln(C/O)² |
| Rogers-Satchell | open, high, low, close | ln(H/C) ln(H/O) + ln(L/C) ln(L/O), unbiased with drift |
| Yang-Zhang | adds the overnight return | overnight var + k · open-to-close var + (1 − k) · Rogers-Satchell |

**Forecasts of the next 21 days of realized variance:** VIX², trailing 21-day realized, EWMA (λ = 0.94, RiskMetrics), GARCH(1,1) by maximum likelihood, and HAR (Corsi), a regression on daily, weekly and monthly realized variance. GARCH and HAR are fitted on 2004 to 2015 and tested on 2016 to 2026. Forecasts are compared by Mincer-Zarnowitz regression (realized on forecast), mean absolute error and bias, in vol points.

## Validation on simulated data

| Test | Result |
|---|---|
| GBM simulated minute by minute, no overnight gap | every estimator recovers 20% within 6% |
| Efficiency | Parkinson and Garman-Klass are 25% less noisy than close-to-close |
| 30% of the variance overnight | Parkinson misses it (below 18%), Yang-Zhang recovers 20% |
| Discrete sampling | with 390 prices a day the high-low range is too narrow: Parkinson 19.5%, Garman-Klass 19.2%; finer sampling reduces the bias |
| GARCH(1,1) on 20,000 simulated days | α and β recovered within 0.015 and 0.02 |
| HAR on a simulated HAR process | coefficients recovered |
| Mutation: Parkinson without the 1/ln 2 factor | test fails |

## Real data: S&P 500 and VIX, January 2004 to 14 December 2026

![Implied vs realized and volatility cone](../results/e07_spx_vol_analytics.png)

### Data quality

Before 2008, Yahoo's daily S&P 500 open is equal to the previous close on most days. The estimators that use the open are therefore computed from January 2008 only. The script detects this automatically.

### Finding 1: range estimators read 15% to 25% below close-to-close on the S&P 500

| Estimator (21 days, 2008 to 2026) | Mean vol | Ratio to close-to-close | Day-to-day noise (log) |
|---|---|---|---|
| Close-to-close | 16.3% | 1.00 | 0.068 |
| Parkinson | 13.0% | 0.80 | 0.043 |
| Garman-Klass | 12.4% | 0.76 | 0.042 |
| Rogers-Satchell | 12.3% | 0.75 | 0.047 |
| Yang-Zhang | 13.9% | 0.85 | 0.042 |

Range estimators are much smoother, as theory says, but they are biased low on the index: they ignore the overnight move (Yang-Zhang fixes part of it), and the daily high and low of an index computed from discrete prints understate the true range. A desk that marks realized vol with Parkinson will think options are richer than they are.

### Finding 2: the variance risk premium is large, persistent and punished in crashes

| | Value |
|---|---|
| Mean VIX | 18.9% |
| Mean realized vol over the following 21 trading days | 15.5% |
| **Mean premium (VIX − realized)** | **3.5 vol points** (median 4.3) |
| Share of days with VIX above subsequent realized | 84% |
| Years with a negative average premium | 2008 only (−2.5 points) |

The five worst days to sell volatility were 14 to 21 February 2020: VIX near 14 to 17%, followed by a realized volatility of 84% to 88% over the next month. Selling options earns the premium most of the time and loses many months of premium in a few weeks: the return distribution of short volatility is strongly left-skewed. This is the risk-neutral crash pricing of note 04 seen from the other side.

### Finding 3: the VIX is the most informative forecast and also the most biased one (2016 to 2026)

| Forecast | Mincer-Zarnowitz R² | Mean absolute error | Bias |
|---|---|---|---|
| VIX² | **0.21** | 6.3 vol pts | **+3.6** |
| Trailing 21-day realized | 0.09 | 5.6 | −0.1 |
| EWMA 0.94 | 0.10 | 5.6 | +0.4 |
| GARCH(1,1) | 0.13 | 5.4 | +0.9 |
| HAR (Parkinson inputs) | 0.17 | **4.5** | −1.6 |

The VIX explains the variations of future realized volatility best, because it contains information that past prices do not (event risk, flows). But it sits 3.6 points too high on average: that bias is the premium. A trader needs both: the VIX to know where volatility is going, a statistical model to know how much of the VIX is premium.

### Finding 4: where volatility stands on 14 December 2026

| | Value |
|---|---|
| S&P 500 close | 6,984.58 |
| VIX | 24.6% |
| Realized vol, last 21 days | 27.3% (close-to-close), 26.5% (Yang-Zhang) |
| Position in the 21-day cone | near the 90th percentile (95th = 30.8%) |
| Realized vol, last 252 days | 15.4%, close to the median |
| GARCH forecast, next 21 days | 21.9% (long-run level 16.5%) |

A short, sharp shock inside a calm year. The VIX (24.6%) is below the volatility just realized (27.3%), which happens on only about 16% of days, but above the GARCH forecast (21.9%), which expects volatility to fall back. With α = 0.10 and β = 0.88, GARCH gives a half-life of about 35 trading days.

## What a trader takes away

- Know what your realized vol estimator measures. On the index, range estimators understate close-to-close volatility by 15% to 25%.
- Implied volatility is a forecast plus a premium. Over 20 years the premium averaged 3.5 vol points and was positive 84% of the time, but it is paid back violently in crashes.
- Read the cone, not one number: today's short-term volatility is high, long-term volatility is normal. Term structure trades (selling short-dated against long-dated volatility, or the reverse) start from this picture.
