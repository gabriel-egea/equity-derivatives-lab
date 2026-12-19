# 23. Surface construction methods: SABR, vanna-volga, eSSVI, arbitrage repair, wings

Doc 16 built the SPX surface with SVI and SSVI. A trading desk keeps several other constructions in its toolbox, each tied to a market habit: SABR for rates and for smooth dynamics, vanna-volga for FX-style three-pillar quotes, polynomials in delta for desks that think in deltas. This doc tests them on the same four SPX chains of 14 December 2026 (spot 6,988.5), then repairs arbitrage in raw quotes, imposes butterfly-free SVI wings, interpolates to an unlisted expiry and reads the tails with Lee's moment formula.

Code: `src/edlab/vol/sabr.py`, `smile_methods.py`, `surface_methods.py`, `smoothing.py`. Experiment: `experiments/e23_surface_methods.py`. Results: `results/e23_surface_methods.json`, figure `results/e23_smile_methods.png`.

## 1. SABR on equity index smiles

SABR has three free parameters per slice once β is fixed: α (vol level), ρ (spot-vol correlation) and ν (vol of vol). Hagan's 2002 expansion and Obloj's 2008 correction share the same correction term; they differ in the leading term, which Obloj rewrites to stay consistent as K moves away from F.

| Expiry | SVI RMSE | SABR β=1 RMSE | SABR β=0.5 (Obloj) | SABR β=0.5 (Hagan) | ρ (β=1) | ν (β=1) |
|---|---|---|---|---|---|---|
| 15 Jan 2027 | 0.53 | 1.00 | 0.79 | 0.80 | −0.74 | 2.68 |
| 19 Mar 2027 | 0.25 | 0.26 | 0.23 | 0.24 | −0.77 | 1.63 |
| 17 Jun 2027 | 0.20 | 0.20 | 0.18 | 0.18 | −0.79 | 1.20 |
| 17 Dec 2027 | 0.09 | 0.08 | 0.13 | 0.13 | −0.80 | 0.82 |

RMSE in vol points, vega-weighted fit on out-of-the-money quotes between 0.6 and 1.3 times the forward.

- From three months out, SABR matches SVI with two fewer parameters. On the one-month slice it cannot bend enough: the SPX short-dated smile is steeper in the put wing than a lognormal SABR allows.
- For β = 1 the Hagan and Obloj formulas coincide exactly, since the rewritten leading term reduces to Hagan's. With β = 0.5 and the same parameters, they differ by at most 0.09 vol points, at the deepest put (4,250). On equity index smiles the Obloj correction is a detail; on low-rate swaption smiles, where Hagan's density turns negative, it matters.
- The fitted ν falls like T^(−0.48) across the four expiries. A diffusive stochastic vol model would make it roughly flat. This −0.5 power is the same signature as the ATM skew power law of doc 16, and is the empirical argument for rough volatility models (Part 9).
- The SABR densities implied by the fits stay non-negative on 0.4F to 1.6F for every slice.

## 2. Vanna-volga and polynomials in delta

Vanna-volga prices any strike from three pillar quotes (25-delta put, ATM, 25-delta call) by adding to the Black price the cost of the portfolio of pillars that hedges its vega, vanna and volga. FX desks build every smile this way from the broker quotes.

| Expiry | Pillar strikes | RMSE between the pillars | Error at the deepest put |
|---|---|---|---|
| 15 Jan 2027 | 6,719 / 7,037 / 7,290 | 0.06 | −66 vol pts (4,250) |
| 19 Mar 2027 | 6,562 / 7,076 / 7,505 | 0.05 | −25 (4,350) |
| 17 Jun 2027 | 6,461 / 7,151 / 7,770 | 0.07 | −17 (4,300) |
| 17 Dec 2027 | 6,393 / 7,298 / 8,227 | 0.08 | −8 (4,400) |

Between the pillars vanna-volga is as good as any parameterization: 0.05 to 0.08 vol points from three numbers. Outside them it collapses (figure): the hedge weights grow with the distance to the pillars, the price adjustment becomes negative and the implied vol falls below the ATM level instead of rising. On an FX smile, symmetric and moderate, this hardly shows. On the SPX skew, where a 4,300 put trades near 40% vol against 20% ATM, vanna-volga cannot be used for the wings.

A degree-4 polynomial in forward delta fits 0.22 vol points at one year but 3.9 points at one month. Delta compresses the wings: every put below 6,000 on the January slice has a delta between 0 and −0.01, so the polynomial has no room to describe a steep left tail. Delta-space fits are a convention for quoting, and a poor fitting space for short-dated index options.

## 3. eSSVI vs SSVI

eSSVI (Hendriks-Martini) lets ρ depend on the ATM total variance θ. On these four slices the fit keeps ρ almost constant: −0.698 at one month, −0.694 at one year. RMSEs are identical to SSVI to the second decimal (2.46 / 0.73 / 0.61 / 0.35). The SSVI misfit at one month (2.5 points, 10 points at the worst strike) comes from the shape of the short smile, which no single SSVI curve can capture, and not from a term structure of correlation. eSSVI earns its keep on surfaces where the skew flattens with maturity faster than the level rises, as on single stocks after earnings.

## 4. Arbitrage in raw quotes and Fengler-style repair

Raw mid prices are not arbitrage-free. Taking out-of-the-money quotes (puts converted to calls through parity with the implied forward and discount factor) and counting violations of the three static conditions:

| Expiry | Quotes | Vertical violations | Butterfly violations | Quotes moved | Median move | Max move | Max move / half-spread | Repaired inside bid-ask |
|---|---|---|---|---|---|---|---|---|
| 15 Jan 2027 | 263 | 5 | 108 | 257 | $0.10 | $1.18 | 1.46 | 96% |
| 19 Mar 2027 | 190 | 0 | 56 | 168 | $0.08 | $0.56 | 0.73 | 100% |
| 17 Jun 2027 | 188 | 0 | 59 | 175 | $0.08 | $0.70 | 0.75 | 100% |
| 17 Dec 2027 | 152 | 0 | 38 | 141 | $0.08 | $0.53 | 0.71 | 100% |

The repair solves the quadratic program of Fengler (2009) directly on call prices: minimize the spread-weighted distance to the mids subject to slope in [−DF, 0], convexity, intrinsic lower bound and DF·F upper bound. A naive solver on raw dollar prices did not converge; rescaling strikes and prices by the forward and passing the linear constraints as matrices to an interior-point method made it reliable (5 to 23 seconds).

Every slice has 38 to 108 butterfly violations at the mid, nearly all between adjacent strikes 5 or 10 points apart where the bid-ask is wider than the convexity being measured. They are noise, and removing them moves prices by 8 to 10 cents, well inside the spread. Only on January, at the 7,000 strike, does the repair have to step 1.5 half-spreads outside the quote. Raw mids cannot feed a density or a local vol surface directly; repaired prices can.

## 5. Butterfly-free SVI wings

Doc 16 found that every unconstrained SVI slice had a negative Durrleman function somewhere on k ∈ [−1.5, 1.5]: minimum g of −0.15, −1.11, −1.44 and −2.11, always far in the wings beyond the quotes. Refitting with a penalty on g < 0 over that axis and on Lee's bound b(1 + |ρ|) ≤ 2:

| Expiry | Unconstrained RMSE | Constrained RMSE | Constrained min g |
|---|---|---|---|
| 15 Jan 2027 | 0.53 | 0.81 | 2e−8 |
| 19 Mar 2027 | 0.25 | 0.37 | 6e−10 |
| 17 Jun 2027 | 0.20 | 0.27 | 5e−10 |
| 17 Dec 2027 | 0.09 | 0.11 | 3e−10 |

Arbitrage-freeness costs 0.02 to 0.3 vol points of fit. The cost lands on the January call wing: the constrained slice runs 5 to 7 points below the market above 8,000 (figure), because SVI cannot rise again on the right while staying convex in price with such a steep left wing. A desk would accept this trade-off for a surface that feeds local vol or a density, and keep the unconstrained fit for quoting.

## 6. Interpolating to an unlisted expiry

The listed SPX expiries jump from 15 January to 19 March. A client asks for 19 February 2027. Interpolating each constrained SVI slice's total variance linearly in time:

| Time measure | Time to 19 Feb | ATM vol |
|---|---|---|
| Calendar days (ACT/365) | 0.1836 | 19.60% |
| Business-day variance clock (weekend days weighted 0.15, from doc 20) | 0.1917 | 19.45% |
| Same clock with one extra event day of weight 2 on 10 Feb (hypothetical release) | | 19.62% |

All vols are quoted against calendar time. The choice of clock moves the answer by 0.15 vol points, about one tick of SPX bid-ask in vol; one event day inside the window moves it back by 0.17. Total variance interpolation is arbitrage-free in time only if total variance increases at every strike, which the constrained slices satisfy.

## 7. Wings: Lee's moment formula and Benaim-Friz tails

Lee (2004) links the slope of total variance in the wings to the highest finite moment of the underlying: if w(k)/|k| tends to β on the right, then E[S^(1+p)] is finite for p < (2−β)²/(8β), and symmetrically on the left. Benaim and Friz (2009) show that, under mild regularity, the same number is the tail index of the density. From the constrained SVI slopes:

| Expiry | Left slope | Right slope | Highest finite moment E[S^p] | Highest finite negative moment E[S^(−q)] |
|---|---|---|---|---|
| 15 Jan 2027 | 0.089 | 0.024 | p < 21.5 | q < 5.1 |
| 19 Mar 2027 | 0.113 | 0.078 | 6.9 | 3.9 |
| 17 Jun 2027 | 0.160 | 0.110 | 5.1 | 2.6 |
| 17 Dec 2027 | 0.183 | 0.153 | 3.8 | 2.2 |

The slopes sit far below Lee's bound of 2, so all these smiles extrapolate without arbitrage. The tail indices fall with maturity: at one month the right tail is thin (moments up to 21), at one year the smile only supports moments of S up to 3.8 and negative moments down to −2.2. Payoffs that grow faster than these powers, such as a contract on S⁴, have no finite price consistent with the one-year smile.

These numbers depend on extrapolating SVI beyond the last quotes, so they carry model risk: an SVI fitted to strikes down to 0.6F decides the slope at 0.1F.

## What a trader takes away

- Use SABR when you want three interpretable parameters and smooth dynamics, from three months out. Its ν term structure is a cheap rough-vol diagnostic.
- Vanna-volga is a pillar interpolator. Never let it extrapolate an equity skew.
- Raw mid quotes contain dozens of butterfly arbitrages per expiry that are pure bid-ask noise. Repair them inside the spread before computing a density.
- An arbitrage-free SVI costs a few tenths of a vol point of fit, concentrated where the smile turns up again.
- An unlisted expiry's vol depends on the clock you use by about one tick; state the clock.
