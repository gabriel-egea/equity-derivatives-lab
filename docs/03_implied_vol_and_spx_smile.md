# 03. Implied volatility and the first real smile

Roadmap: Part 6 (implied volatility), first items of Part 8 (skew metrics). Code: `src/edlab/vol/implied.py`. Tests: `tests/test_implied_vol.py`. Experiment: `experiments/e03_spx_smile.py`.

## Questions

1. How do you invert Black prices reliably, including far wings and very short expiries?
2. What does the SPX smile look like once the forward is right?
3. How much of the equity skew is explained by the change of units seen in note 01?

## Method

The solver works on the normalized Black price β = price / (DF·√(F·K)), which depends only on x = ln(F/K) and the total volatility s = σ√T. Three design choices, each one fixing a failure seen in practice:

1. **Always invert the out-of-the-money option.** An in-the-money price is converted to its out-of-the-money counterpart through put-call parity before solving. The time value of a deep in-the-money option disappears in floating-point rounding (note 01), while the out-of-the-money price keeps full relative precision even at 1e−179.
2. **Newton on the logarithm of the price.** Far in the wings the price is exponentially small, so a Newton step on the price itself is useless. On log β the function is close to linear in s.
3. **A bracket that never fails.** Every Newton step that leaves the current bracket [lo, hi] is replaced by bisection, so the solver cannot diverge.

Prices outside the no-arbitrage bounds return NaN instead of a wrong number.

## Validation

| Test | Result |
|---|---|
| Round trip on 200 cases: moneyness 0.5 to 2, maturity 1 day to 10 years, vol 3% to 150% | relative error below 1e−9, 6 iterations on average, 13 at most (one-day option 20% out of the money, price 1e−179) |
| Deep out-of-the-money one-week put, price below 1e−6 | exact |
| In-the-money call vs out-of-the-money put, same strike | same vol to 1e−10 |
| Prices outside the bounds (negative, below intrinsic, above the forward) | NaN |
| Bachelier (normal) vol inversion | round trip to 1e−8 |

A first version needed 50 iterations on easy cases: Newton had converged after 3, but the bracket update then treated the exact answer as outside the bracket and restarted a bisection. The convergence test now runs before the bracket test.

## Real data: SPX, 14 December 2026, expiry 19 March 2027

The forward (7,076.16) and the discount factor come from the put-call parity fit of note 02. Every out-of-the-money quote is inverted at the bid, the ask and the mid.

![SPX smile](../results/e03_spx_smile.png)

| Quantity | Value |
|---|---|
| Out-of-the-money quotes inverted | 268 of 268 |
| ATM forward vol | 19.6% |
| Vol at 90% of the forward | 25.8% |
| Vol at 110% of the forward | 14.6% |
| **90/110 skew** | **11.2 vol points** |
| 25-delta put strike / vol | 6,560 / 24.2% |
| 25-delta call strike / vol | 7,506 / 16.2% |
| 25-delta risk reversal (call − put) | −8.1 vol points |
| 25-delta butterfly | +0.5 vol points |
| Bid-ask width within ±10% of the forward | 0.13 vol points |

### Finding 1: the equity skew is mostly dynamics

Note 01 showed that a market moving in constant price steps shows about 2 points of 90/110 skew in Black terms. The SPX shows 11.2. About 9 of the 11 points therefore come from the dynamics: crash risk and the fall of the index coinciding with a rise in volatility.

### Finding 2: the vols displayed by Yahoo are wrong by about 2 points, in opposite directions

Yahoo's puts sit about 2.1 vol points below ours, and its calls about 1.9 points above. Near the money the gap opens to roughly 6 points, a jump exactly at the forward that a real smile cannot have. The pattern is the signature of a wrong forward: with a forward that is too low, puts look cheap and calls look expensive. Our smile, computed with the forward read from the options, is continuous through the money.

### Finding 3: the market is tight

Near the money, the bid-ask spread is about 0.13 vol points, so differences of a few tenths of a point between two smile fits are already meaningful.

## What a trader takes away

- Invert out-of-the-money options, on the log of the price, with a bracket.
- Compute vols with your own forward. Vols from a screen built on someone else's forward can be off by several points, and the error looks like skew.
- The SPX three-month 90/110 skew is about 11 points, of which only about 2 are a change of units. The rest is what equity option traders are paid to manage.
