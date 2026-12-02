# Lift tests against demand-driven spend

Script `scripts/lift_tests.py`, config `configs/lift_tests.yaml`, core
environment (NumPy only, under a minute). Library: `mmm_design.lift`.

## Question

When spend follows demand, the MMM estimate of the long-run ROAS is biased.
How much of that bias does a lift test remove, as a function of its length,
and does it matter how the test is corrected for the carryover that falls
outside its window?

## Capture fraction

A lift test adds spend Delta for D weeks and measures the incremental sales
over those D weeks and c weeks after. With geometric adstock the share of the
long-run effect g Delta D that falls inside the window is

    pi(alpha, D, c) = 1 - alpha^(c+1) (1 - alpha^D) / (D (1 - alpha)),

so the shortfall 1 - pi decays like 1/D, not geometrically. Meridian's
duration adjustment (as documented for its `CalibrationBuilder`) divides the
experiment ROI by the share of a single pulse captured in D weeks, with
alpha = 0.5 and a maximum lag of 8 by default; that share reaches 1 after nine
weeks, while pi(0.5, 9, 0) = 0.89. `mmm_design.lift` has both, with a direct
simulation of the adstock to check the formula (`tests/test_lift.py`).

## Design

Linear regime of the reference model: y = Z gamma + theta A(alpha) + d + eps,
104 weeks, Z the intercept, trend and two Fourier pairs, noise sd 5, true
ROAS g = theta / (1 - alpha) = 2, alpha in {0.3, 0.5, 0.7}. Demand d is an
unobserved AR(1) shock (sd 5, coefficient 0.7) that also moves spend:
x = 10 + planned + response * d, with planned an AR(1) (sd 2, coefficient 0.7)
and response +0.3 (pro-cyclical budget) or -0.3 (counter-cyclical).

- MMM: profile least squares, alpha on a grid of 397 points in (0, 1), theta
  by least squares with the nuisance projected out; 4000 data sets per cell.
- Lift test: extra spend 5 per week for D in {1, ..., 16} weeks, no cooldown,
  measured lift with noise sd 5 per week, lift ROI = measured lift / (5 D).
- Four versions of the lift ROI: as measured; divided by Meridian's capture
  proportion with its variance inflated as Meridian inflates the prior sd;
  divided by pi with alpha from the MMM fit; divided by pi with the true
  alpha.
- Combination: precision weighting of the lift ROI and the MMM estimate, which
  is the posterior mean whether the lift enters as a Gaussian prior on the
  ROAS or as a Gaussian likelihood term (the two coincide in this linear,
  Gaussian approximation). The MMM variance is the spread of its estimates
  across data sets (from the interquartile range: a few fits put alpha near 1
  and give very large estimates), which is more than a user would know.

With fixed weights the bias of the combined estimate is
w (c - 1) g + (1 - w) b, where c g is the mean of the lift ROI and b the bias
of the MMM; the column `predicted_bias` checks this against the simulation.

Outputs: `results/lift_tests/lift_tests.csv` (one row per spend response,
alpha, length and version: mean and median bias, the predicted bias, RMSE,
mean lift weight), `results/lift_tests/mmm_bias.csv`,
`figures/lift_capture.pdf`, `figures/lift_residual_bias.pdf`,
`figures/lift_numbers.tex`.

## Running

Actions -> Run experiment: script `lift_tests.py`, config empty, env `core`.

## Local result (same config)

- MMM alone: median bias +59%, +55%, +44% (alpha 0.3, 0.5, 0.7) with
  pro-cyclical spend; -37%, -22%, -24% with counter-cyclical spend, where
  25-54% of fits put alpha at the edge of (0, 1).
- With the true alpha the corrected lift test is unbiased, and the combined
  estimate keeps (1 - w) of the MMM bias: +32% after a 4-week test and +11%
  after 16 weeks at alpha 0.5, pro-cyclical. Precision weighting does not see
  the bias of the MMM.
- The uncorrected and Meridian-corrected lift ROI underestimate g. With
  pro-cyclical spend this offsets the MMM bias and they look best; with
  counter-cyclical spend the two errors add (-42% and -38% after 4 weeks at
  alpha 0.7).
- Plugging in alpha from the confounded MMM is unreliable: with
  counter-cyclical spend the MMM overestimates alpha, the correction
  overshoots, and the combined estimate is +51% off after 4 weeks at
  alpha 0.5.

The test itself can identify alpha: the lift measured in cooldown weeks
decays by a factor alpha per week. Not yet evaluated here.
