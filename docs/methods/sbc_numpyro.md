# Simulation-based calibration of NUTS on the one-channel model

Fit script: `scripts/sbc_numpyro.py` (numpyro environment), config
`configs/sbc_numpyro.yaml`. Summary: `scripts/sbc_summary.py` (core
environment). Library: `mmm_design.sbc` (ranks, simultaneous ECDF band,
chi-squared test, coverage). Run with Actions -> Run sharded experiment:

| field | value |
| --- | --- |
| fit_script | `sbc_numpyro.py` |
| config | `sbc_numpyro.yaml` |
| env | `numpyro` |
| shards_dir | `results/sbc_numpyro/shards` |
| summary_script | `sbc_summary.py` |
| summary_args | (empty) |

Outputs: `results/sbc_numpyro/{shards/, ranks.csv, summary.csv}`,
`figures/sbc_numpyro_ecdf.pdf`, `figures/sbc_numpyro_table.tex`,
`figures/sbc_numpyro_numbers.tex`. Needs the calendars of the pseudo-Bayesian
and Laplace-optimal runs in `results/`.

## What it checks

The model fitted is exactly the model simulated from, so this checks the
computation (NUTS in NumPyro), not the model. Per prior (moderate, vague),
calendar (slow sinusoid, historical AR(1), U1-optimal and U2-optimal for the
vague prior, slow sinusoid at amplitude 0.05) and replication: parameters
from the prior, data from the model, NUTS with default initialisation (2
chains, 500 + 500 iterations, target acceptance 0.95, tree depth at most 8),
ranks of the prior draw among 100 thinned posterior draws for the four
parameters, the marginal ROAS and the log-likelihood of the data (Modrák et
al. 2023). Diagnostics per fit: divergences, share of iterations at the
tree-depth cap, split R-hat, bulk ESS, run time.

## Practical notes

- Memory grows by about 20 MB per call of NumPyro's `MCMC.run`, whatever the
  chain method and whether model arguments are jitted (measured on
  2026-11-25, NumPyro 0.22.0, JAX 0.12.1; cause not identified). With 200
  fits per shard that is about 5 GB, within the 16 GB of a GitHub runner;
  keep shards at or below about 250 fits.
- Helper functions are compiled once at module level; building closures per
  task made memory grow faster.
- About 7 to 8 seconds per fit on one CPU core; 2000 fits take about 25
  minutes per shard with ten shards.
