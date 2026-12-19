# Data sources

Raw files live in `data/raw/` (not versioned). All prices are end-of-day unless stated.

| File | Content | Source, retrieval date |
|---|---|---|
| `spx_20261214_exp*.csv` | SPX option chains (Jan, Mar, Jun, Dec 2027 expiries), bid, ask, last | Yahoo Finance option pages, 14 Dec 2026 |
| `spx_daily_ohlc.csv`, `vix_daily.csv` | S&P 500 OHLC and VIX close, 2004 to 14 Dec 2026 | Yahoo Finance, 14 Dec 2026 |
| `vix9d_daily.csv`, `vix3m_daily.csv`, `vix6m_daily.csv`, `vvix_daily.csv`, `skew_daily.csv` | CBOE volatility indices | Yahoo Finance history, 19 Dec 2026 |
| `spy_daily.csv`, `spy_dividends.csv`, `aapl_daily.csv`, `aapl_dividends.csv` | ETF and stock prices with cash dividends | Yahoo Finance history, 19 Dec 2026 |
| `es_daily.csv` | E-mini S&P 500 front future (continuous) | Yahoo Finance `ES=F`, 19 Dec 2026 |
| `sx5e_daily.csv`, `nky_daily.csv` | Euro Stoxx 50 and Nikkei 225 | Yahoo Finance history, 19 Dec 2026 |
| `putidx_daily.csv` | CBOE S&P 500 PutWrite index (PUT) | Yahoo Finance history, 19 Dec 2026 |
| `spx_5min.csv` | S&P 500 5-minute bars, 19 Nov to 18 Dec 2026 (UTC timestamps) | Yahoo Finance intraday, 19 Dec 2026 |
| `spx_1min.csv`, `spy_1min.csv` | S&P 500 and SPY 1-minute bars, 14 to 18 Dec 2026 (UTC timestamps) | Yahoo Finance intraday, 19 Dec 2026 |
| `aapl_options_20261218/exp*.csv` | AAPL option chains, expiries 15 Jan to 19 Mar 2027: bid, ask, last, volume, open interest, last trade date | Yahoo Finance option pages, quotes of 18 Dec 2026 |
| `aapl_earnings_dates.csv` | AAPL earnings report dates 2015 to 2026 (all after the close) | EODHD earnings calendar, 19 Dec 2026 |
| `megacap_options_20261218/*_exp20270319.csv` | 19 Mar 2027 chains of AAPL, MSFT, NVDA, AMZN, GOOGL, META and SPX (SPX: last prices only) | Yahoo Finance option pages, quotes of 18 Dec 2026 |
| `megacap_daily.csv` | Adjusted closes of AAPL, MSFT, NVDA, AMZN, GOOGL, META, 2015 to 18 Dec 2026 | Yahoo Finance history, 19 Dec 2026 |
| `vix1d_daily.csv`, `dspx_daily.csv` | Cboe 1-day VIX (from Apr 2023) and S&P 500 Dispersion Index (from May 2024) | Yahoo Finance history, 19 Dec 2026 |

Cboe implied correlation indices on 18 Dec 2026 (Yahoo quote pages; no history available there): COR1M 12.70, COR3M 13.38. Market capitalizations of the six megacaps used as weights: Yahoo quotes of 18 Dec 2026.
