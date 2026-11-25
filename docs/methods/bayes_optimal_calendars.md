# Calendars optimal for the Laplace criterion

Script: `scripts/bayes_optimal_calendars.py`, config
`configs/bayes_optimal_calendars.yaml`, outputs in
`results/bayes_optimal_calendars/`, `figures/bayes_optimal_calendars.pdf`,
`figures/bayes_optimal_table.tex` and `figures/bayes_optimal_numbers.tex`.
Needs `results/pseudo_bayes_design/calendars.csv` (the U1-optimal calendars)
and reuses model, priors and evaluation sizes from `configs/bayes_design.yaml`.

## Method

`U2` is minimised by projected gradient (spend in [0, 2 x mean], fixed mean)
on 128 fixed prior draws and noise vectors, from three starts: the U1-optimal
calendar of the same prior and two random calendars. The gradient goes
through the posterior mode by implicit differentiation:
`mmm_design.bayes.laplace_criterion` finds the mode without gradients, then
takes one Newton step with gradients, whose derivative at the mode is the
implicit-function derivative. A unit test checks it against central finite
differences in which the mode is recomputed. Calendars are then scored on
200 fresh draws per prior.

## What the run shows (2026-11-25, CPU, about 14 minutes)

- Tight prior: the U2-optimal calendar lowers the geometric-mean posterior sd
  of the marginal ROAS by about 11% on fresh draws (paired difference in U2
  -0.226, se 0.006), while its Cramér-Rao bound is about 31% worse. It puts
  more weeks at the spend bounds (47% against 32%).
- Moderate prior: about 2% (difference -0.049, se 0.013); the best start was
  the U1-optimal calendar, so the optimum stays close to it.
- Vague prior: about 3% (difference -0.061, se 0.036), not distinguishable
  from zero.
- With 32 draws in the optimisation (first run, not kept) the vague-prior
  optimum was worse than the U1 optimum on fresh draws while looking better in
  sample: the sample-average approximation overfits when the prior is wide.

## Caveats

- Local optima: three starts only.
- Laplace approximation throughout; see `docs/methods/laplace_check.md`.
