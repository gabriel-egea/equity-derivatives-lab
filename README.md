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
| 17 | Engineering and validation | in progress |
| 1 | Closed forms | Black-Scholes-Merton, Black-76, Bachelier and 15 Greeks done ([doc](docs/01_black_family.md)) |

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
