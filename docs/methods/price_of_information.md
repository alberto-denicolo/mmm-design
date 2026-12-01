# Price of information

Script: `scripts/price_of_information.py`, config
`configs/price_of_information.yaml`, outputs in
`results/price_of_information/`, `figures/price_frontier.pdf`,
`figures/price_optimised_calendars.pdf` and `figures/price_numbers.tex`
(LaTeX macros with every number quoted in the paper).

## Question

Varying spend around a fixed budget costs revenue where the response is
concave and can raise it where it is convex. How much revenue does a given
precision of the long-run marginal ROAS `g_m = beta S'(a_bar) / (1 - alpha)`
cost, and which calendar is cheapest?

## Two regimes

**Known response shape, small amplitude (theory, paper Section 5).** The
information is that of the linear model with `theta = beta S'(a_bar)` and the
cost is `beta |S''(a_bar)| Var(A) / 2`. The cheapest calendar is a single
sinusoid at the lowest admissible frequency, and the frontier is a hyperbola,
`loss * T Var(g_m) / sigma^2 = kappa(omega_0)`, in closed form
(`mmm_design.price.frontier_constant`).

**Unknown shape, exact model (this script).** One channel, geometric adstock,
Hill saturation with `(beta, K, s, alpha)` all unknown, intercept, trend and
two Fourier pairs profiled out, T = 104 weeks, spend between 0 and twice its
mean, budget fixed. For each calendar the script computes exactly the
Cramér-Rao relative standard deviation of `g_m` (Fisher information by JAX
autodiff) and the revenue change, including carryover past the window.

Calendar families: slow sinusoid and on/off (optimal in the known-shape
theory) at amplitudes 0.05-1; a historical-looking AR(1) calendar; and
calendars optimised for `log Var(g_m) + penalty * loss` by projected gradient
with restarts.

## What the first run shows (2026-11-24, CPU, about 50 s)

- At the concave operating point `a_bar = K` the known-shape optima are far
  from the exact frontier. The precision lost to the unknown curvature does
  not vanish at small amplitude: it matches the linear model augmented with
  `delta^2` and `delta^3` regressors, and the cubic term is strongly
  correlated with `delta`.
- On/off calendars keep the adstock at two levels and so cannot separate slope
  from curvature (the Hill nonsingularity theorem needs four levels); they
  never reach a useful precision.
- Calendars optimised directly use many spend levels held for several weeks;
  they reach a given precision at a fraction of the revenue cost of the slow
  sinusoid. The exact figures are in `figures/price_numbers.tex`.
- At the convex operating point `a_bar = 0.4 K` every family raises revenue
  while it informs.

## Caveats

- Local design at the true parameters; a Bayesian version averages over a
  prior on `(K, s)`, which should reduce the penalty of the unknown shape.
- Projected gradient with restarts finds local optima; the optimised frontier
  is an upper bound on the true one.
- The loss at the target precision in `figures/price_numbers.tex` is
  interpolated: points of a family are ordered by loss and `log(rel_sd)` is
  interpolated linearly in the loss between the two points that straddle the
  target. On the grid of 11 penalties the optimised value falls between
  penalties 100 and 50.
- The historical calendar is one realisation of a random path. Twenty other
  realisations (seeds `seed + 1` to `seed + 20`, at `a_bar = K` only) are in
  `results/price_of_information/historical_seeds.csv`; 5 of 20 reach the
  target, at losses between 6.7% and 7.5% (run of 2026-11-29).
- Adding penalties changes how many random numbers are drawn before the
  second operating point, so its historical calendar differs from runs with
  the older 6-penalty grid.
