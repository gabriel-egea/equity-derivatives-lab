# 27. Microstructure noise, earnings vol, implied correlation, 0DTE and the vol state

This doc closes the volatility analytics part with five measurements that need data beyond a daily index series: minute bars, a single-stock option chain around an earnings date, the option chains of the six largest S&P 500 members, the one-day VIX, and twelve years of the VIX term structure and SKEW.

New data (`data/SOURCES.md`): one-minute SPX and SPY bars for 14 to 18 December 2026; AAPL option chains for five expiries quoted on 18 December 2026 and its 48 earnings dates since 2015; March 2027 chains for AAPL, MSFT, NVDA, AMZN, GOOGL, META and SPX on the same day; daily adjusted closes of the six since 2015; the Cboe VIX1D (since April 2023) and S&P 500 dispersion index DSPX (since May 2024). Code: `src/edlab/analytics/microstructure.py`, `events.py`, `correlation.py`, `intraday.py`, `state_pca` in `termstructure.py`. Experiment: `experiments/e27_kernels_events_correlation_0dte.py`; results in `results/e27_kernels_events_correlation_0dte.json` and `results/e27_kernels_correlation_0dte.png`.

## 1. Microstructure noise and realized kernels

Realized variance summed over very short returns is biased by microstructure noise: if each observed log price is the efficient price plus an independent error of variance ω², RV over n returns picks up 2nω² of pure noise. Two families of estimators remove it:

- **Two-scale RV** (Zhang, Mykland, Aït-Sahalia 2005): average the RVs of k sparse subgrids and subtract the noise estimated from the dense grid.
- **Realized kernel** (Barndorff-Nielsen, Hansen, Lunde, Shephard 2008): add Parzen-weighted autocovariances of returns up to a bandwidth H ≈ 3.51·ξ^0.8·n^0.6, where ξ² is the noise-to-signal ratio.

On simulated paths with 20,000 returns and noise nearly three times the size of the per-step efficient move, plain RV is biased by a factor of 17; both estimators land within about 10% of the true integrated variance (tests in `tests/test_vol_analytics_3.py`).

On real one-minute bars the picture is different:

| Series, 14-18 Dec 2026 | RV 1 min | RV 5 min | RV 30 min | Realized kernel | Two-scale | Lag-1 autocorrelation |
|---|---|---|---|---|---|---|
| SPX index | 12.6% | 13.0% | 13.3% | 12.7% | 13.3% | +0.008 |
| SPY ETF | 13.1% | 13.1% | 13.3% | 12.9% | 13.2% | −0.018 |

Annualized vols, averaged over the five days. The kernel bandwidth chosen by the formula is 1 to 5 lags: at one minute the bid-ask bounce of SPY is barely visible (noise of 0.2 to 1.5 basis points), and the SPX index, computed from 500 last trades, has none at all. The signature plot (figure) even rises with the sampling interval, from 12.6% at one minute to 13.3% at fifteen minutes. That is the signature of positive autocorrelation at horizons of a few minutes: the index lags because some of its members have not traded yet, and intraday trends are smoothed. Noise-robust estimators matter at tick frequency and for single stocks; for an index sampled at one minute or more, the bias runs the other way, and five-minute RV remains the sensible default.

## 2. Earnings volatility: the AAPL move priced for 28 January 2027

Apple reports after the close on 28 January 2027. An option expiring after that date carries one extra day of variance, the earnings jump; an option expiring before does not. With total variance w(T) = σ_base²·T + σ_E²·1{T > t_E}:

| Expiry | ATM vol | Forward |
|---|---|---|
| 15 Jan 2027 | 21.7% | 339.0 |
| 22 Jan 2027 | 21.2% | 338.9 |
| 29 Jan 2027 (first after the report) | 23.8% | 339.1 |
| 19 Feb 2027 | 27.4% | 332.1 |
| 19 Mar 2027 | 27.3% | 330.5 |

Two-expiry estimate (22 and 29 January): event standard deviation 3.67%, an expected absolute move of **±2.93%**. A least-squares fit over all five expiries gives ±3.17%. The February and March quotes were captured when AAPL traded about 2% lower within the day (their put-call parity forwards sit at 331 instead of 339), so the two-expiry estimate from the consistent January weeklies is the reliable one. Once the earnings day is removed, the base vol of the January expiries is 20.7% to 21.7%.

Against history, the day-after-earnings moves of the 48 reports since 2015:

| Period | Mean absolute move | Median | Share of reports beating ±2.93% | Long straddle P&L per report |
|---|---|---|---|---|
| 2015-2026 (48 reports) | 3.67% | 3.65% | 56% | +0.74% of spot |
| Last 12 reports (2024-2026) | 2.41% | 1.63% | 33% | −0.51% of spot |

The earnings day moves AAPL by a root mean square of 4.4%, 2.4 times a normal day (1.8%). Over the full sample, buying the straddle into the report at today's implied move would have paid; over the last three years, Apple's reports moved the stock less and selling it would have paid. The market prices a move between the two regimes. This is the decision every single-stock desk makes four times a year per name: the implied move is a number to compare with the distribution of past moves, conditioned on the regime.

## 3. Implied and realized correlation

The variance of an index is the variance of a weighted basket: σ_I² = Σw_i²σ_i² + ρ·Σ_{i≠j} w_i w_j σ_i σ_j for an average correlation ρ. Solving for ρ with implied vols gives the implied correlation that Cboe publishes as COR1M and COR3M (top 50 members): 12.7 and 13.4 on 18 December 2026.

Applied naively to only the six largest members, with weights renormalized among them, the same formula gives an implied correlation of −0.02. The March 2027 ATM vols explain why:

| | SPX | AAPL | MSFT | NVDA | AMZN | GOOGL | META |
|---|---|---|---|---|---|---|---|
| ATM vol, 19 Mar 2027 | 15.3% | 27.3% | 38.3% | 54.4% | 35.6% | 37.0% | 41.1% |

At zero correlation the six-name basket already has a vol of 16.0%, above the index. At COR3M's 13.4% correlation it would be 20.4%, at the six names' own recent realized correlation (37%) 26.3%. The other 494 members, with their lower vols and their diversification, are what bring the index down to 15%. Implied correlation needs the whole basket, or at least enough of it to carry most of the weight; a top-6 shortcut produces a meaningless number.

Realized correlation among the six, over 63-day windows since 2015 (figure): median 0.51, from 0.28 (10th percentile) to 0.72 (90th), peak 0.88 in May 2020. It moves with the VIX (correlation of the two series 0.47): in a sell-off everything falls together. In 2026 it dropped to an unusually low 0.07 before recovering to 0.37 by December, the regime in which the six megacaps traded on their own news.

Dispersion, the vol of the six around the basket, averaged 24.7 vol points since May 2024; the Cboe dispersion index DSPX (an implied measure over the S&P 500) averaged 33.9 over the same period and stood at 35.3 on 18 December, against a realized megacap dispersion of 34.7. The dispersion trade of Part 13 sells index vol and buys member vol to collect that gap.

## 4. 0DTE: the one-day VIX

VIX1D measures the implied vol of SPX options expiring on the next trading day. From April 2023 to December 2026 (919 days), against the next day's SPX move:

| Comparison | Mean implied absolute move | Mean realized | Ratio | Share of days realized > implied |
|---|---|---|---|---|
| Close to close | 0.73% | 0.66% | 1.10 | 37% |
| Open to close | 0.73% | 0.53% | 1.37 | 26% |

One-day options are priced 10% above the move they cover, close to close. Measured open to close the ratio rises to 1.37, because VIX1D at the close also prices the overnight gap: the session alone moves 20% less than the close-to-close day. VIX1D is lower than VIX9D on a median day (ratio 0.86, from 0.70 to 1.08): one-day vol is cheap except before events. By target weekday, the one-day vol is highest for Monday (15.6, it carries the weekend) and Friday (15.3), lowest for Tuesday (13.1).

Within the day, variance is not spent evenly. On the five sessions of one-minute bars, the first 30 minutes carry 18% of the day's variance and the first hour 32%; the last 30 minutes carry 8% (figure). An at-the-money 0DTE straddle on 18 December (VIX1D 14.87, spot 7,301) is worth $54.6 at the open. After one hour it is worth $44.9 if time decay follows the variance clock, against $50.2 if it followed the calendar. Theta on a 0DTE option is front-loaded: a market maker who marks it with linear time overvalues it by about $5 for most of the morning.

## 5. PCA of the daily volatility state

A full daily surface PCA needs a history of option chains, which `scripts/collect_chain.py` accumulates from now on; `state_pca` applies to any matrix of daily surface states. With the series available today, the daily vol state is the VIX term structure at four tenors (9 days, 30 days, 3 and 6 months) plus SKEW, over 3,948 days since 2011:

| Factor, daily log changes | Share of variance | Loadings (VIX9D, VIX, VIX3M, VIX6M, SKEW) |
|---|---|---|
| 1. Level | 75.1% | 0.48, 0.51, 0.51, 0.50, −0.06 |
| 2. Skew | 19.8% | 0.02, 0.05, 0.03, 0.02, **1.00** |
| 3. Term structure slope | 4.1% | 0.77, 0.12, −0.32, −0.54, 0.00 |

The skew is a factor of its own: daily SKEW changes are almost uncorrelated with VIX changes (−0.06), so a book hedged for vega is not hedged for skew. Adding VIX1D (893 days since 2023), a third factor appears with a loading of 0.92 on VIX1D alone and 9% of the variance: the one-day vol moves on its own, driven by the event calendar, and needs its own hedge.

## What a trader takes away

- At one-minute sampling the SPX index has no bid-ask noise; its intraday autocorrelation is positive. Use five-minute RV for indices and noise-robust kernels for ticks and single stocks.
- AAPL options price a ±2.9% earnings move. History since 2015 says 3.7%; the last three years say 2.4%. That gap is the trade.
- Implied correlation needs the whole index. Megacap realized correlation swings from 0.1 to 0.9 and rises with the VIX.
- One-day options are priced 10% over their realized move; their theta is concentrated in the first hour.
- Level, skew and term slope are three separate risks; the one-day vol is a fourth.
