# equity-derivatives-lab: roadmap

The goal is to rebuild, module by module, the toolkit an equity derivatives trader at an options market maker or a bank desk works with every day: market conventions, pricing, implied volatility, surface construction, volatility analytics, models, risk, hedging, market making, volatility trading, exotics and structured products.

Every module answers concrete trading questions with a measured, tested result. Every module ends with a page in `docs/` stating the question, the method, the number, the figure and what a trader takes away from it.

Levels: **[core]** what every trader is expected to master, **[adv]** what a desk uses daily, **[expert]** research-level or specialist desk tools.

---

## Part 0. Market infrastructure and conventions

A trader reads the forward, the dividends and the borrow out of the options before looking at volatility. Errors here contaminate everything downstream.

- [x] [core] Day count conventions (ACT/365, ACT/360), business-day calendars, exchange holidays
- [x] [core] Contract specifications: multiplier, exercise style, cash vs physical settlement, AM vs PM settlement, standard monthlies, weeklies, 0DTE
- [x] [adv] Volatility time vs calendar time: weighting weekends, holidays and event days in the variance clock
- [x] [core] Discount curves: OIS bootstrapping (SOFR, €STR), discount factor interpolation
- [x] [core] Dividends: discrete cash vs proportional vs continuous yield, ex-dates, dividend forecasts
- [x] [adv] Implied forward from put-call parity across strikes, implied dividends (spot-free, from two expiries), implied borrow rate
- [x] [adv] Box spreads and the implied financing rate; conversions and reversals
- [x] [adv] Hard-to-borrow names: how borrow cost distorts put-call parity and American early exercise
- [x] [core] Data pipeline: option chain ingestion, cleaning (zero bids, crossed or stale quotes, outliers), mid vs microprice, storage in Parquet
- [x] [core] Daily snapshot collector to build our own history of option chains

**Observe:** implied forward vs spot-carry forward; implied dividends vs announced dividends; dispersion of implied borrow across strikes; how much a stale quote moves a fitted smile.

## Part 1. Closed forms and analytic approximations

- [x] [core] Black-Scholes-Merton, Black-76 on forwards, Bachelier (normal model)
- [x] [adv] Displaced diffusion (shifted lognormal), CEV
- [x] [core] Digital (cash and asset-or-nothing), gap, power options
- [x] [adv] Exchange option (Margrabe), spread option (Kirk), quanto options
- [x] [adv] Compound options (Geske), chooser options
- [x] [adv] Continuous single barriers (Reiner-Rubinstein)
- [x] [adv] Lookbacks (Goldman-Sosin-Gatto), double barriers (Ikeda-Kunitomo), one-touch and no-touch
- [x] [core] Geometric Asian closed form; arithmetic Asian approximation (Levy)
- [x] [adv] Basket options by moment matching
- [x] [adv] American approximations: Barone-Adesi-Whaley, Bjerksund-Stensland 2002
- [x] [adv] American approximation: Ju-Zhong (superseded by the exact ALO method, doc 21)
- [x] [expert] American options by integral equation (Andersen-Lake-Offengelden fast method)
- [x] [adv] Discrete dividends in Black-Scholes: escrowed dividend model and its bias, Haug-Haug-Lewis corrections
- [x] [core] Analytic Greeks of order 1 and 2 (delta, gamma, vega, theta, rho, vanna, volga, charm)
- [x] [adv] Order 3 and dual Greeks (speed, color, zomma, ultima, dual delta, dual gamma)

**Observe:** where each American approximation breaks; escrowed-dividend error vs a tree with discrete dividends; Bachelier vs Black on short-dated options.

## Part 2. Lattice methods

- [x] [core] CRR binomial, European and American
- [x] [adv] Jarrow-Rudd, Tian, Leisen-Reimer (no oscillation, order 2)
- [x] [adv] Trinomial trees (Boyle, Kamrad-Ritchken)
- [x] [adv] Convergence acceleration: Richardson extrapolation, Black-Scholes at the penultimate step (BBS)
- [x] [adv] Discrete cash dividends in trees (non-recombining fix)
- [x] [expert] Implied trees (Derman-Kani-Chriss trinomial), adaptive mesh near the strike (Figlewski-Gao)
- [x] [core] Greeks from the tree nodes

**Observe:** convergence order of each tree; oscillation with N; early exercise boundary of an American put; dividend-driven early exercise of an American call.

## Part 3. PDE methods

- [x] [core] Explicit, implicit and Crank-Nicolson schemes; von Neumann stability
- [x] [adv] Rannacher smoothing; non-uniform grids concentrated at the strike and barriers
- [x] [adv] American options: PSOR, penalty method
- [x] [adv] American options: Brennan-Schwartz, Ikonen-Toivanen operator splitting
- [x] [adv] Barriers on the grid; discrete dividends as jump conditions
- [x] [expert] 2D PDE for Heston with ADI schemes (Douglas, Craig-Sneyd, Hundsdorfer-Verwer)
- [x] [expert] Forward PDE (Fokker-Planck / Dupire) to price all strikes in one solve
- [x] [core] Greeks from the grid

**Observe:** order 2 convergence of Crank-Nicolson; spurious gamma oscillations without Rannacher; explicit scheme blow-up past the stability limit; speed vs accuracy against trees.

## Part 4. Monte Carlo

- [x] [core] Exact GBM simulation; Euler, Milstein and log-Euler schemes; weak vs strong error
- [x] [adv] Heston simulation: full truncation Euler, Andersen QE scheme
- [x] [expert] Heston simulation: Broadie-Kaya exact scheme
- [x] [core] Variance reduction: antithetic, control variates (single, multiple, regression-based)
- [x] [adv] Importance sampling for deep out-of-the-money options, stratification, moment matching, conditional Monte Carlo
- [x] [adv] Quasi-Monte Carlo: scrambled Sobol, Brownian bridge construction, randomized QMC error bars (Halton and PCA still to do)
- [x] [adv] American options: Longstaff-Schwartz; dual upper bound (Andersen-Broadie) [expert]
- [x] [core] Multi-asset: Cholesky; repairing a non positive-definite correlation matrix (Higham)
- [x] [adv] Discrete vs continuous barrier: Brownian bridge crossing probability, Broadie-Glasserman-Kou correction
- [x] [adv] Monte Carlo Greeks: bump with common random numbers, pathwise, likelihood ratio, mixed estimators
- [x] [expert] Adjoint algorithmic differentiation (AAD) for all Greeks at once
- [ ] [adv] Performance: vectorization, Numba, a C++ kernel through pybind11

**Observe:** error vs CPU time for each variance reduction; QMC vs MC convergence rate; Longstaff-Schwartz bias vs the PDE price; Greeks noise by estimator.

## Part 5. Fourier and transform methods

- [x] [adv] Characteristic functions: Black-Scholes, Merton, Heston, Bates, Variance Gamma, NIG, CGMY
- [x] [adv] Carr-Madan FFT
- [x] [adv] Fractional FFT
- [x] [adv] COS method (Fang-Oosterlee), Lewis formula
- [x] [adv] Pricing a full strike strip in one pass; use inside calibration loops

**Observe:** precision vs number of terms; speed of a full-surface reprice; failure modes (damping parameter, truncation range).

## Part 6. Implied volatility and quoting conventions

- [x] [core] Solvers: Newton, Brent, initial guesses (Brenner-Subrahmanyam, Corrado-Miller)
- [x] [adv] Jäckel-style solver: machine precision in three iterations (rational Householder with regime-dependent objectives)
- [x] [adv] De-americanization: implied European prices from American quotes; using OTM options only
- [x] [core] Strike spaces: absolute strike, K/F, log-moneyness, standardized moneyness k/(σ√T), delta space (spot, forward, premium-adjusted)
- [x] [core] ATM definitions: ATM spot, ATM forward, delta-neutral straddle
- [x] [core] Bid and ask implied vols, vol spread, vega weighting

**Observe:** solver failures on short-dated deep OTM options; error from ignoring early exercise on American single-stock options; how the smile looks in each strike space.

## Part 7. Volatility surface construction

- [x] [core] From raw chains to clean per-expiry smiles
- [x] [adv] SVI raw parameterization (natural and jump-wings still to do)
- [x] [adv] SSVI: arbitrage-free surface by construction (Gatheral-Jacquier conditions)
- [x] [adv] eSSVI (ρ depending on θ)
- [x] [adv] SABR (Hagan expansion, Obloj correction)
- [x] [adv] Polynomial-in-delta fits; vanna-volga construction
- [x] [expert] Arbitrage-free smoothing of call prices by quadratic programming (Fengler)
- [x] [core] Static arbitrage checks: calendar (total variance increasing in maturity), butterfly (Durrleman condition), vertical spreads
- [x] [adv] Arbitrage repair of a fitted surface
- [x] [core] Interpolation in total variance across maturities; event-weighted time
- [x] [adv] Wing extrapolation: Lee moment formula, Benaim-Friz tail asymptotics
- [x] [adv] Arbitrage-free SVI wings: fit constrained by g ≥ 0 on a wide log-moneyness axis (the current fit fails beyond 2x the forward, see doc 12)
- [x] [core] Risk-neutral density (Breeden-Litzenberger)
- [x] [adv] Risk-neutral moments: model-free implied variance, skewness and kurtosis (Bakshi-Kapadia-Madan)
- [x] [adv] Replicating the VIX calculation from an SPX chain
- [x] [core] Fit diagnostics: residuals in vol and in vega-scaled price, share of fitted vols inside the bid-ask

**Observe:** fit quality of each parameterization; arbitrages present in raw quotes; implied density vs lognormal; our VIX replica vs the published index.

## Part 8. Volatility analytics

This is where views are formed: is volatility rich or cheap, is skew too steep, is an event mispriced.

- [x] [core] Realized volatility estimators: close-to-close, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang; efficiency and bias
- [x] [adv] Intraday realized variance, bipower variation (jump detection)
- [x] [adv] Realized kernels (microstructure noise)
- [x] [adv] Volatility forecasting: EWMA, GARCH(1,1), HAR-RV; implied vol as a forecast (Mincer-Zarnowitz regressions)
- [x] [adv] GJR-GARCH and EGARCH (leverage effect in the variance equation)
- [x] [core] Volatility cones, IV rank and IV percentile
- [x] [core] Variance risk premium: implied vs subsequently realized, by maturity, conditional on regime, tail behaviour
- [x] [core] Skew metrics: 25-delta and 10-delta risk reversals and butterflies, skew slope, skew term structure and its 1/√T scaling, CBOE SKEW index
- [x] [adv] Implied vs realized skewness; spot-vol correlation and vol beta (leverage effect)
- [x] [core] Term structure: contango vs backwardation, inversion in sell-offs
- [x] [adv] Event volatility: extracting the implied earnings move from the term structure, comparison with historical earnings moves
- [x] [adv] Term-structure dynamics: PCA of daily VIX curve changes (level, slope, curvature)
- [x] [adv] PCA of the daily vol state (VIX term structure, SKEW, VIX1D); full-surface version awaits the chain history being collected
- [x] [adv] Smile dynamics: skew stickiness ratio, minimum variance delta (doc 09)
- [x] [adv] Vol of vol: VVIX, smile convexity
- [x] [adv] Implied correlation from index and constituent vols; realized correlation; dispersion
- [x] [expert] Intraday volatility seasonality
- [x] [expert] 0DTE dynamics

**Observe:** sign, size and tails of the variance risk premium; earnings moves priced vs realized; how ATM vol moves per 1% spot move; the three principal components of surface moves.

## Part 9. Local, stochastic and jump models

- [x] [adv] Dupire local volatility from an arbitrage-free SVI surface; pricing under local vol by PDE and Monte Carlo
- [x] [expert] Andreasen-Huge local vol calibration
- [x] [adv] Heston: calibration with COS across expiries, Feller condition
- [x] [adv] Heston: parameter stability over time (variance part on 16 years of VIX term structure; full smile needs a chain history)
- [x] [adv] Bates and SVJ (stochastic vol with jumps), single-expiry calibration
- [x] [adv] SABR dynamics vs SABR as a smile formula; normal SABR
- [x] [adv] Merton jump diffusion; Variance Gamma, NIG, CGMY
- [x] [adv] Kou double-exponential jumps
- [x] [expert] Bergomi forward variance models
- [x] [expert] Local-stochastic volatility with leverage function (particle method of Guyon and Henry-Labordère)
- [x] [expert] The ATM skew power law measured on the SPX (T^-0.42)
- [x] [expert] Rough volatility (rough Bergomi, hybrid scheme)
- [x] [adv] Forward smile under each model

**Observe:** each model calibrated to the same vanillas; dispersion of exotic prices across models (model risk); forward smile flattening under local vol; short-maturity skew under diffusions vs jumps vs rough vol.

## Part 10. Risk and book management

- [x] [core] Cash Greeks: dollar delta, dollar gamma, vega per vol point, theta per day
- [x] [core] Book aggregation over hundreds of positions; netting
- [x] [adv] Vega bucketing by expiry; normalized vega (√T weighting); vega by strike or delta (skew risk)
- [x] [adv] Shadow Greeks: smile-adjusted delta and gamma
- [x] [core] Scenario grids spot x vol
- [x] [adv] Surface shift scenarios from PCA (parallel, tilt, twist)
- [x] [adv] Historical stress replays: 2008, 2015, February 2018 (Volmageddon), March 2020, 2022 (1987 needs pre-2004 data)
- [x] [adv] VaR and Expected Shortfall of an options book: delta-gamma vs full revaluation
- [x] [adv] VaR backtesting (Kupiec, Christoffersen)
- [x] [core] Daily P&L explain (Greeks Taylor vs full revaluation), unexplained P&L monitoring
- [x] [expert] FRTB P&L attribution test (Spearman, Kolmogorov-Smirnov)
- [x] [adv] Risk limits; margin concepts (SPAN, portfolio margin)

**Observe:** where a short-vol book loses in each historical stress; delta-gamma VaR error on a short-gamma book; P&L explain residual with and without second order terms.

## Part 11. Hedging

- [x] [core] Delta, delta-gamma, delta-vega hedging
- [x] [adv] Hedge optimization across available instruments (least squares on Greeks with transaction costs)
- [x] [core] Discrete hedging error theory (Boyle-Emanuel, Derman-Kamal); vol mismatch P&L and the risk floor
- [x] [adv] Transaction costs: Leland, Whalley-Wilmott bands
- [ ] [adv] Transaction costs: Hoggard-Whalley-Wilmott, Zakamouline
- [x] [adv] Smile-adjusted (minimum variance) delta
- [ ] [adv] Static hedging: Carr-Madan replication, static barrier replication (Derman-Ergener-Kani), put-call symmetry (Carr-Bowie)
- [x] [core] Gamma scalping
- [ ] [adv] Hedging with futures vs stock; cross-hedging a single stock with an index (beta, basis risk)
- [x] [adv] Gap risk: what cannot be hedged under jumps
- [ ] [expert] Deep hedging (Buehler et al.)

**Observe:** risk reduction per strategy at equal cost; optimal rebalancing frequency vs costs; gamma scalping P&L vs realized vol; residual risk after a gap.

## Part 12. Market making and microstructure

- [x] [core] Theoretical value from the surface; edge vs mid
- [x] [adv] Quote width as a function of vega and adverse selection risk
- [ ] [adv] Quote width as a function of vol of vol and liquidity
- [x] [adv] Inventory-aware quoting: Avellaneda-Stoikov, Guéant-Lehalle-Fernandez-Tapia, extended to vega inventory
- [x] [adv] Order flow simulation with informed and noise traders; fill probabilities
- [x] [adv] Adverse selection measurement with markouts
- [x] [core] Order book basics: microprice, order imbalance
- [ ] [core] Order book basics: tick size, queue priority
- [x] [adv] Auto-hedging rules and delta thresholds
- [x] [core] Market maker P&L decomposition: spread capture, inventory P&L, hedging cost
- [x] [core] Parity trades: box spreads; early exercise of American calls before a dividend
- [ ] [core] Parity trades: conversions and reversals against synchronous futures
- [x] [core] Expiry management: pin risk, assignment risk
- [ ] [adv] ETF and index arbitrage basics

**Observe:** edge captured vs quote width; P&L lost to informed flow; impact of inventory skewing on risk and profit; pin risk P&L distribution at expiry.

## Part 13. Volatility strategies and backtesting

- [x] [core] Structure builder: straddle, strangle, butterfly, condor, risk reversal, calendar, diagonal, ratio spreads, seagull; payoff and Greeks profiles
- [x] [adv] Variance swaps: replication (Demeterfi-Derman-Kamal-Zou)
- [ ] [adv] Variance swaps: discrete monitoring, caps
- [x] [adv] Volatility swaps and the convexity adjustment (Brockhaus-Long)
- [ ] [adv] Corridor variance; gamma swaps
- [ ] [adv] VIX futures term structure, roll yield, VIX options
- [x] [core] Systematic strategies: delta-hedged short straddles, variance risk premium harvesting, tail hedging cost
- [ ] [core] Put writing with historical option prices
- [ ] [adv] Skew trades (risk reversals), term structure trades (calendars), earnings straddles
- [ ] [expert] Dispersion: short index vol, long constituent vol
- [x] [core] Backtest hygiene: look-ahead bias, drawdowns, deflated Sharpe ratio, sensitivity to roll dates
- [ ] [core] Backtest costs, slippage and margin
- [ ] [adv] Strategy P&L attribution into gamma, vega and theta

**Observe:** returns and tails of short-vol strategies including 2018 and 2020; cost of permanent tail hedging; variance swap vs ATM vol spread (convexity).

## Part 14. Exotic options

- [x] [core] Barriers (single, double), touch and no-touch, under flat, local and stochastic vol
- [ ] [core] Partial and window barriers, digitals with call-spread overhedge
- [x] [core] Asian options, lookbacks
- [x] [adv] Forward-start options, cliquets and ratchets (forward smile sensitivity)
- [x] [adv] Compound and chooser options
- [ ] [adv] Multi-asset: best-of, worst-of, rainbow, basket, spread, outperformance, quanto
- [ ] [adv] Options on realized variance and volatility
- [x] [adv] Model reserves: local vs stochastic vol prices
- [ ] [adv] Pricing reserves: barrier shift, overhedge

**Observe:** barrier price under flat vol vs local vol vs Heston; Greeks of barriers near the barrier; cliquet price sensitivity to the forward smile; worst-of sensitivity to correlation.

## Part 15. Structured products and hybrids

- [x] [core] Capital protected notes, reverse convertibles, barrier reverse convertibles
- [x] [core] Autocallables: memory coupon (snowball)
- [ ] [core] Autocallables: phoenix, step-down barriers
- [ ] [adv] Worst-of autocallables (correlation risk)
- [ ] [adv] Accumulators and decumulators; range accruals; CPPI
- [x] [core] Issuer funding spread, margin, solving the free parameter at par
- [ ] [adv] Risk retained by the issuer: correlation, skew, dividends, vega sign flip near the autocall barrier, gap risk; how desks recycle that risk
- [ ] [adv] Convertible bonds (Tsiveriotis-Fernandes): equity-credit hybrids
- [ ] [adv] Basics of counterparty and funding adjustments (CVA, FVA) on equity derivatives
- [ ] [core] PRIIPs performance scenarios and the key information document

**Observe:** coupon sensitivity to vol, rates, dividends and correlation; issuer Greeks of an autocall book; convertible delta through the credit cycle.

## Part 16. Trading intuition

The questions market makers use to test how traders think under uncertainty.

- [x] [core] Expected value, variance and sizing: Kelly criterion and fractional Kelly
- [x] [core] Bayesian updating from order flow
- [x] [core] Market-making games: quoting a fair value and width on an uncertain quantity, updating after fills
- [x] [adv] Simulated trading games: adverse selection and the winner's curse

**Observe:** growth and drawdown of full vs fractional Kelly; how quickly quotes converge when updating on fills.

## Part 17. Engineering and validation

- [x] [core] Architecture: products, models and methods as independent objects
- [ ] [core] Test suite: exact identities, cross-method agreement, convergence orders, Greeks vs finite differences
- [ ] [core] Benchmark suite: accuracy vs CPU time for every method
- [ ] [core] Reproducible experiments: one script per figure or number, results regenerated by one command
- [x] [core] Continuous integration with GitHub Actions
- [ ] [adv] Performance: Numba, a C++ Monte Carlo kernel

---

## Build order

| Phase | Parts | Outcome |
|---|---|---|
| A | 17, 0, 1 (core), 2 (core), 4 (core), 6 (core) | Clean architecture, forward and dividends from data, first pricing methods, implied vol |
| B | 7, 8 (core) and the snapshot collector | A real fitted surface and the first volatility views |
| C | 10, 11 | Risk and hedging of a book, daily P&L explain |
| D | 12, 16 | Market making simulation and trading intuition |
| E | 1, 2, 3, 4, 5 (adv) | The full set of numerical methods, cross-validated |
| F | 9, 8 (adv) | Smile models, model risk, advanced vol analytics |
| G | 13 | Volatility strategies and backtests |
| H | 14, 15 | Exotics and structured products |
| I | [expert] items | Research-level extensions |

## Data

| Source | Content | Cost |
|---|---|---|
| Yahoo Finance | Spot history, option chain snapshots | Free |
| CBOE | VIX, VIX9D, VIX3M, VVIX, SKEW history | Free |
| Own collector | Daily option chain history, built from the start of phase B | Free |
| OptionMetrics via WRDS | Historical option data and surfaces | Through a university subscription if available |
