# equity-derivatives-lab

A toolkit that rebuilds, module by module, what an equity derivatives trader works with every day: market conventions and implied forwards, pricing methods cross-validated against each other, implied volatility and arbitrage-free surfaces, volatility analytics, smile models, book risk and P&L explain, hedging, market making, volatility strategies, exotics and structured products.

Each module answers a concrete trading question with a measured result and the test that proves it. The full plan, with progress checkboxes, is in [ROADMAP.md](ROADMAP.md).

## Status

| Part | Topic | Status |
|---|---|---|
| 0 | Market conventions | implied forward and financing rate from put-call parity, tested on real SPX options ([doc](docs/02_implied_forward.md)) |
| 6 | Implied volatility | robust solver; real SPX smile: 11.2-point 90/110 skew ([doc](docs/03_implied_vol_and_spx_smile.md)) |
| 7 | Volatility surface | SVI fit, Durrleman arbitrage check, risk-neutral density of the S&P 500 ([doc](docs/04_svi_and_risk_neutral_density.md)) |
| 2 | Lattice methods | CRR, Jarrow-Rudd, Tian, Leisen-Reimer, trinomial, BBS, Richardson; early exercise on SPX-like puts ([doc](docs/05_lattice_methods.md)) |
| 4 | Monte Carlo | exact and discretized paths, antithetics, control variates, Sobol, pathwise and LR Greeks, barrier corrections; SPX barrier price moves 7x with the vol choice ([doc](docs/06_monte_carlo_and_barriers.md)) |
| 8 | Volatility analytics | 5 realized vol estimators, GARCH, HAR, vol cones; 20-year variance risk premium of 3.5 vol pts ([doc](docs/07_realized_vol_and_variance_risk_premium.md)) |
| 10 | Book risk | cash Greeks, scenario grids, P&L explain, stress replays, VaR/ES; a short-vol SPX book loses $26M on 16 Mar 2020 ([doc](docs/08_book_risk_and_stress.md)) |
| 11 | Hedging | discrete error, cost-risk frontier, Whalley-Wilmott, gamma scalping SPX 2004-2026 (−19% of premium per month), minimum-variance delta, gap risk ([doc](docs/09_hedging.md)) |
| 12 | Market making | Avellaneda-Stoikov, Glosten-Milgrom, adverse selection, SPX option desk on 2004-2026 moves (Sharpe 3.6 to 4.2 with vega skewing), box rates, pin risk ([doc](docs/10_market_making.md)) |
| 16 | Trading intuition | Kelly on real strategies (μ/σ² says 40x for a short straddle, the tail says 10x), market-making game, winner's curse ([doc](docs/11_trading_intuition.md)) |
| 3 | PDE methods | Crank-Nicolson + Rannacher, American (penalty, PSOR), barriers, discrete dividends, Dupire forward PDE reprices the SPX smile to 0.001 vol pt and exposes an SVI wing arbitrage ([doc](docs/12_pde_methods.md)) |
| 5 | Fourier methods | COS, Carr-Madan FFT, Lewis; seven models calibrated to the SPX smile in seconds (Bates 0.16 vol pt RMSE, Heston degenerate on one expiry) ([doc](docs/13_fourier_methods_and_levy_models.md)) |
| 1 (adv) | Closed-form exotics | digitals, barriers, lookbacks, Asians, compound, chooser, CEV, BAW, BS2002, each checked by an independent method; skew is a third of an ATM SPX digital; barrier model risk ([doc](docs/14_closed_form_exotics.md)) |
| 4 (adv) | Advanced Monte Carlo | Heston QE vs Euler on SPX parameters, Longstaff-Schwartz with dual bounds, importance sampling (up to 94x fewer paths), Higham repair ([doc](docs/15_monte_carlo_advanced.md)) |
| 7-9 | SPX surface | four expiries, spot-free implied dividends (1.0-1.7%), SVI arbitrage across strikes and maturities, SSVI, ATM skew ∝ T^-0.42 (H ≈ 0.08), joint Heston/Bates fail the short end ([doc](docs/16_spx_volatility_surface.md)) |
| 13 | Volatility strategies | VIX rebuilt from the chain (24.44 vs 24.61), variance 4-5 pts over ATM, short variance 2004-2026 (skew −4.9), tail hedge cost, deflated Sharpe ([doc](docs/17_volatility_strategies.md)) |
| 14-15 | Exotics and structured products | local vol (SSVI), Heston, Bates on the same SPX surface: autocall coupon 7.1% to 9.1%, cliquet 2.2x apart between smile models, 60% knock-in ≈ 9.5% vs 0.7% under flat vol ([doc](docs/18_exotics_and_structured_products_across_models.md)) |
| 8 (adv) | Term structure, skew, vol of vol | VIX curve inverted 7.7% of days, one factor explains 95% of curve moves, implied skewness −2.8 vs realized −1.7, EGARCH beats GARCH, 13% of variance overnight ([doc](docs/19_term_structure_skew_vol_of_vol.md)) |
| 0 (adv) | Market infrastructure | NYSE calendar matches all 5,774 SPX trading days since 2004, weekend weighs 0.15 day per day in the variance clock, parity curve and dividends, borrow, chain cleaning, snapshot collector ([doc](docs/20_market_infrastructure.md)) |
| 1-2 (adv) | Dividends and American methods | escrowed model misprices a 1y SPY call by $0.34, exercise SPY Jan calls ≤ 625 before the 18 Dec ex-date, ALO exact to 10⁻⁵ in 15 ms, implied trees fail on the SPX skew ([doc](docs/21_dividends_and_american_methods.md)) |
| 6 (adv) | Implied vol conventions | IV solver in 3 iterations (37x faster), de-americanization removes a 3.2-pt bias on 110% puts, ATM and 25-delta conventions on the SPX ([doc](docs/22_implied_vol_conventions.md)) |
| 7 | Surface construction methods | SABR (Hagan, Obloj), vanna-volga, delta polynomials, eSSVI, Fengler repair of 266 raw-quote arbitrages inside the spread, butterfly-free SVI, Lee tails ([doc](docs/23_surface_construction_methods.md)) |
| 9 | Local vol, SABR dynamics, Kou | Dupire LV from arbitrage-free SVI, Andreasen-Huge fit to 0.01-0.06 vol pts in 0.08 s, SABR formula vs model, normal SABR, skew-stickiness ratio 1.5 from 20 years of VIX, Kou vs Merton ([doc](docs/24_local_vol_sabr_dynamics_kou.md)) |
| 9 | Rough Bergomi, Bergomi 2F, LSV, forward smile | rough Bergomi picks H = 0.1 and matches the SPX skew power law (−0.39 vs −0.41); forward skew 4.4 pts under local vol vs 7.9-8.7 under stochastic vol; Heston κ at its bounds 27% of days over 16 years ([doc](docs/25_rough_bergomi_lsv_forward_smile.md)) |
| 3-5 | Expert numerics | Brennan-Schwartz and Ikonen-Toivanen American solvers, Heston ADI (Douglas, CS, MCS, HV) at 10⁻⁴ in 1 s, Broadie-Kaya exact simulation with Bessel branch tracking, AAD giving 15 Greeks for 2.4 prices, fractional FFT 750× more accurate than FFT at N = 256 ([doc](docs/26_expert_numerics.md)) |
| 8 | Noise, earnings, correlation, 0DTE | realized kernels and two-scale RV; AAPL prices a ±2.9% earnings move vs 3.7% historical; megacap correlation 0.1-0.9 tracking the VIX; VIX1D 10% above next-day realized; skew and 1-day vol as separate factors ([doc](docs/27_kernels_events_correlation_0dte.md)) |
| 10 | Book risk, advanced | shadow delta of a hedged SPX book from −$7.8M to +$8.6M with the smile dynamics; +$331k total vega that is −$213k normalized; VaR rejected by Kupiec and Christoffersen; FRTB PLA red with one vol factor, amber with bucketed vega; Reg T 33× portfolio margin ([doc](docs/28_book_risk_advanced.md)) |
| 1 | Closed forms | Black-Scholes-Merton, Black-76, Bachelier and 15 Greeks done ([doc](docs/01_black_family.md)) |
| 17 | Engineering and validation | 929 tests on Python 3.10 and 3.12 in CI; every module mutation-checked (a deliberately broken formula must fail a test) |

## What the data said (SPX and VIX, 2004 to 14 December 2026)

1. The VIX can be rebuilt from the January 2027 SPX chain: 24.44 against 24.61 published. A variance swap trades 4 to 5 vol points above ATM vol ([doc 17](docs/17_volatility_strategies.md)).
2. Implied dividends come out of two expiries without the spot: 1.0% to 1.7% a year ([doc 16](docs/16_spx_volatility_surface.md)).
3. The market prices a fall below 80% of the forward by March 2027 at 5.1%, against 1.4% for a lognormal ([doc 4](docs/04_svi_and_risk_neutral_density.md)).
4. The ATM skew decays like T^-0.42 across four expiries, the rough-volatility signature, and Heston calibrated to all four misses the one-month skew by 4 vol points ([doc 16](docs/16_spx_volatility_surface.md)).
5. Implied vol exceeded realized vol by 3.5 points on average, on 84% of days ([doc 7](docs/07_realized_vol_and_variance_risk_premium.md)). Selling one-month variance at the VIX won 82% of months with a skew of −4.9 ([doc 17](docs/17_volatility_strategies.md)). Buying straddles and scalping gamma lost 19% of the premium per month ([doc 9](docs/09_hedging.md)).
6. A delta-hedged dealer book of SPX options would have lost $26.2M on 16 March 2020, and a delta-gamma VaR understates its risk by a factor of 7.6 ([doc 8](docs/08_book_risk_and_stress.md)).
7. The mean-variance Kelly rule sizes a short straddle at 40x notional; September 2008 wipes out anything above 10.8x ([doc 11](docs/11_trading_intuition.md)).
8. An ATM SPX digital is worth 59.2% with the skew and 47.4% without it ([doc 14](docs/14_closed_form_exotics.md)).
9. Same surface, four models: a one-year autocall pays 3.8% under flat vol and 7.1% to 9.1% under smile models; a cliquet varies by a factor of five ([doc 18](docs/18_exotics_and_structured_products_across_models.md)).
10. Checking arbitrage only where quotes exist is not enough: the SVI fits are arbitrageable in their wings, which a forward Dupire PDE exposed ([doc 12](docs/12_pde_methods.md)).

## Reading order

Pricing foundations: docs 1, 2, 3, 5, 6, 12, 13, 14, 15. Volatility: docs 4, 7, 16. Trading: docs 8, 9, 10, 11, 17. Products: doc 18.

## Repository layout

```
src/edlab/      the library
tests/          automated tests: identities, cross-method agreement, convergence, Greeks
docs/           one page per module: question, method, result, what a trader takes away
experiments/    one script per number or figure quoted in the docs
results/        generated tables and figures
```

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Author

Gabriel Egea, CY Tech (applied mathematics and AI).
