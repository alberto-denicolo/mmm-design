# Fully Bayesian design criteria

Script: `scripts/bayes_design.py`, config `configs/bayes_design.yaml`, outputs
in `results/bayes_design/`, `figures/bayes_criteria.pdf`,
`figures/bayes_nested_bias.pdf`, `figures/bayes_table.tex` and
`figures/bayes_numbers.tex`. Library: `mmm_design.bayes`. Candidate calendars
are read from `results/pseudo_bayes_design/calendars.csv`, so the
pseudo-Bayesian script must have been run first.

## Model and priors

Unconstrained parameters `phi = (logit alpha, log s, log r, log c)`, with
`r = a_bar / K` and `c = beta S(a_bar)`. Beta prior on alpha, log-normal on
s, r and c; the three priors of the pseudo-Bayesian study plus a log-normal
on c (median 20, log-sd 0.1 / 0.3 / 0.6). Noise sd known. Intercept, trend and
Fourier terms have a flat prior and integrate out exactly, leaving the
likelihood of the residuals orthogonal to them.

## Criteria

- `U1`: prior mean of the log Cramér-Rao relative variance of g_m (as in the
  pseudo-Bayesian study, now on the same draws as `U2`). Computed through the
  QR factor of the Jacobian: forming `J'J` gave negative variances from
  rounding for calendars of amplitude 0.05.
- `U2`: preposterior mean of the log relative posterior variance of g_m under
  the Laplace approximation (mode by damped Newton from the true value, 40
  steps; Hessian by autodiff with eigenvalues floored).
- `EIG`: expected information gain about phi, nested Monte Carlo with a
  multivariate t (5 df) importance proposal centred at the Laplace mode.
- `EIG_alpha`: Laplace approximation of the information gain about logit
  alpha alone.

200 prior draws per prior; the same draws and noise for every calendar, so
calendar comparisons are paired. Calendars: those of the pseudo-Bayesian study
plus shrunk versions `x_bar + a (x - x_bar)` of the slow sinusoid and of the
vague-prior design, `a` in {0.01, 0.05, 0.15, 0.4}.

## What the run shows (2026-11-24, CPU, about 3 minutes)

- `U1` and `U2` rank calendars similarly overall (rank correlation 0.92 to
  0.97); about 5% of pairs are ordered differently.
- As the amplitude shrinks, `U1` grows like `-2 log a` while `U2` levels off at
  the value given by the Laplace approximation of the prior; under the
  moderate prior `U2` at `a = 0.01` equals that limit to two decimals.
- The disagreements are among weakly varying calendars: at `a = 0.4` the
  designed calendar beats the slow sinusoid by `U1` and loses by `U2`.
- The information gain about all of phi prefers, under the vague prior, the
  calendar designed with a revenue penalty, which is the worst designed
  calendar by `U1` and `U2`.
- Nested Monte Carlo with prior inner draws is useless at these sizes (bias
  about 29 nats at M = 16, still 0.75 at M = 4096, huge Monte Carlo error);
  with Laplace-t draws the bias is 0.26 nats at M = 4 and close to the 1/M
  rate. Richardson extrapolation helps only for the Laplace-t estimator.
- A Gaussian Laplace proposal gave a bias decaying slower than 1/M in a first
  run (not kept); the t proposal fixed it.

## Caveats

- No calendar is optimised for `U2` yet: that needs the gradient of the
  Laplace mode with respect to the calendar (implicit differentiation).
- Newton starts at the true parameter; multimodality would go unnoticed. The
  NUTS comparison (`docs/methods/laplace_check.md`) is the check.
