# Laplace against NUTS

Script: `scripts/laplace_check.py`, config `configs/laplace_check.yaml`, run in
the **numpyro** environment. Outputs in `results/laplace_check/` and
`figures/laplace_check_table.tex`. Uses the calendars and priors of
`configs/bayes_design.yaml`.

For three calendars (slow sinusoid, vague-prior design, slow sinusoid at
amplitude 0.05) and two priors (moderate, vague), simulates 20 data sets from
the prior, fits each by NUTS on exactly the log density used by the Laplace
step (`mmm_design.bayes`), and compares the log relative posterior variance of
g_m and the posterior variance of logit alpha. NUTS: 2 chains, 500 warm-up and
1000 draws each, target acceptance 0.95, started at the Laplace mode.

## Preliminary run (8 data sets per cell, local, target acceptance 0.8)

- Moderate prior: Laplace and NUTS agree to within 0.1 in log relative
  variance for every data set; no divergences.
- Vague prior: Laplace is above NUTS by about 0.2 to 0.3 on average (so `U2`
  is conservative there), with errors up to 0.9 on single data sets, and NUTS
  reports divergent transitions (36 and 74 in two cells), so the NUTS
  reference is itself doubtful there. The full run raises the target
  acceptance to 0.95.

Expected run time on GitHub Actions: about an hour.
