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
