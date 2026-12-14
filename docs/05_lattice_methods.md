# 05. Lattice methods and the value of early exercise

Roadmap: Part 2 (lattice methods). Code: `src/edlab/methods/trees.py`. Tests: `tests/test_trees.py`. Experiment: `experiments/e05_trees.py`.

## Questions

1. Which tree should a desk use, and how fast does each one converge?
2. What is early exercise worth on index puts at today's rates?

## Methods

All binomial trees share the same backward induction, V = e^{−rΔt}[p·V_up + (1 − p)·V_down], with max(V, exercise value) at every node for American options. They differ in how u, d and p are chosen:

| Scheme | Choice | Idea |
|---|---|---|
| CRR (Cox-Ross-Rubinstein) | u = e^{σ√Δt}, d = 1/u | recombining, symmetric in log space |
| Jarrow-Rudd | log steps centred on the drift (r − q − σ²/2)Δt | equal-probability tree, re-balanced to be risk-neutral |
| Tian | u, d match the first three moments of the lognormal step | better matching of skewness |
| Leisen-Reimer | p = h(d₂), p* = h(d₁) with the Peizer-Pratt inversion h; odd N | the tree is built so that the terminal node at the strike reproduces N(d₁), N(d₂) |
| Trinomial (Kamrad-Ritchken) | three branches, stretch λ = √1.5 | a explicit finite-difference scheme in disguise |
| BBS smoothing | Black-Scholes values at the penultimate step | removes the kink of the payoff from the grid |
| Richardson | (N₂·P(N₂) − N₁·P(N₁)) / (N₂ − N₁) | cancels the leading 1/N error term |

Greeks come from the first two time steps: delta from the two nodes at step 1, gamma from the three nodes at step 2, theta from the middle node at step 2 after removing the delta and gamma moves.

## Validation

| Test | Result |
|---|---|
| European price vs Black-Scholes, every scheme, call and put | within 3e−3 (CRR, JR, Tian at N = 2000) and 2e−5 (Leisen-Reimer at N = 201) |
| Leisen-Reimer convergence order | error divided by 3 to 5 when N doubles |
| Put-call parity inside the tree | exact to 1e−10 |
| American put across CRR, Leisen-Reimer, trinomial | agree to 2e−3 |
| American call, no dividend | equals the European call to 1e−12 |
| American call, 8% dividend yield, deep in the money | worth more than the European |
| Tree Greeks vs closed form | delta to 2e−3, gamma to 5e−4 |
| Mutations: Leisen-Reimer with d₁ and d₂ swapped; early exercise removed | 5 and 2 tests fail |

## Convergence (European call, S = 100, K = 105, T = 0.75, σ = 25%)

![Convergence](../results/e05_trees.png)

| Method | Fitted order | Error at N = 400 | Error at N = 1600 | Time at N = 1600 |
|---|---|---|---|---|
| CRR | 0.7 (oscillating) | 2.5e−3 | 1.3e−3 | 6.8 ms |
| Jarrow-Rudd | oscillating | 3.3e−3 | 1.2e−3 | 6.6 ms |
| Tian | 1.3 | 3.5e−3 | 4.3e−4 | 6.6 ms |
| **Leisen-Reimer** | **2.0** | **2.7e−6** | **1.7e−7** | 6.5 ms |
| CRR + BBS | 1.0 | 1.5e−3 | 3.7e−4 | 7.2 ms |
| CRR + BBS + Richardson | 1.1 | 6.2e−5 | 2.2e−5 | 10.4 ms |
| Trinomial | 0.8 | 1.9e−3 | 5.4e−4 | 12.6 ms |

For the same cost, Leisen-Reimer is about 7,600 times more accurate than CRR. CRR oscillates because the strike falls on or between nodes depending on the parity of N (note 01 of the old project), which is why its fitted order is unstable.

## Real data: the value of early exercise on S&P 500 puts

SPX options are European, but SPY options and single-stock options are American. Using the real March 2027 forward (7,076.16), the option-implied rate (4.84%), a 1.2% dividend yield and the SVI vol at each strike (note 04), Leisen-Reimer with Richardson gives:

| Strike / forward | Vol | European put | American put | Early exercise premium |
|---|---|---|---|---|
| 0.85 | 29.4% | 68.2 | 68.8 | 0.6 pts (0.9%) |
| 0.95 | 22.6% | 168.5 | 171.3 | 2.7 pts (1.6%) |
| 1.00 | 19.5% | 276.9 | 283.5 | 6.7 pts (2.4%) |
| 1.10 | 14.8% | 726.0 | 774.4 | 48.4 pts (6.7%) |
| 1.20 | 14.4% | 1,398.7 | 1,481.9 | 83.3 pts (6.0%) |
| 1.30 | 19.4% | 2,097.2 | 2,189.6 | 92.3 pts (4.4%) |

With rates near 5%, holding a deep in-the-money put means giving up interest on the strike. The American put at 130% of the forward is worth almost exactly its intrinsic value (2,189.6 against 9,199 − 7,009 = 2,190): it should be exercised immediately. Even at the money, early exercise is worth 2.4% of the option.

## What a trader takes away

- Use Leisen-Reimer (odd N) for vanilla American options; CRR is only a teaching tool.
- Never compute an implied vol from an American price with a European formula: at 5% rates the error at the money is already 2.4% of the price, more in the money. This is the de-americanization item of Part 6.
- Early exercise value grows with rates and with moneyness. In a 5% world, deep in-the-money puts on American-style underlyings trade at parity.
