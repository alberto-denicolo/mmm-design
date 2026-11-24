# Pseudo-Bayesian design

Script: `scripts/pseudo_bayes_design.py`, config
`configs/pseudo_bayes_design.yaml`, outputs in `results/pseudo_bayes_design/`,
`figures/pseudo_bayes_calendars.pdf`, `figures/pseudo_bayes_table.tex`,
`figures/pseudo_bayes_priors.tex` and `figures/pseudo_bayes_numbers.tex`.
Library: `mmm_design.hill_model` (exact Fisher information of the Hill model
in JAX, shared with `scripts/price_of_information.py`).

## Criterion

`U1(x) = E_prior[ log(Var(g_m) / g_m^2) ]`, the prior expectation of the log
Cramér-Rao relative variance of the long-run marginal ROAS, with
`(beta, K, s, alpha)` unknown and intercept, trend and two Fourier pairs
profiled out; optionally plus a penalty on the expected revenue loss.

The logarithm is a deliberate change from the plain expectation
`E_prior[Var / g_m^2]`: under a vague prior that expectation is dominated by the
few draws where `g_m` is close to zero, and a calendar optimised for it on 32
draws scored very badly on fresh draws.

## Setup

T = 104 weeks, spend in [0, 2 x mean] with fixed mean, three priors (tight,
moderate, vague) centred at alpha = 0.5, s = 2, a_bar / K = 1. 32 fixed draws
inside the optimisation (common random numbers), 400 fresh draws per prior to
score every calendar. Compared calendars: local optimum at the prior centre,
pseudo-Bayesian optimum under each prior with and without revenue penalty, a
slow sinusoid and a historical-looking AR(1) calendar.

## What the first run shows (2026-11-24, CPU, about 30 s)

- Each pseudo-Bayesian calendar is the best or close to the best under its
  own prior.
- The gain over the local calendar grows with the vagueness of the prior: under
  the vague prior about 12% on the geometric-mean relative sd and 25% on its
  90th percentile; under the tight prior the vague-prior calendar is about 12%
  worse than the local one.
- Slow sinusoid and historical calendars are far behind all designed ones.
- Designed calendars use many spend levels held for several weeks; the vaguer
  the prior, the more levels.

## Caveats

- Still a Fisher-information criterion: the fully Bayesian expected posterior
  variance is the next step.
- 32 draws inside the optimisation; local optima from projected gradient.
