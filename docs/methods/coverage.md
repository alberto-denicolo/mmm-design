# Coverage of the marginal ROAS on data from the reference model

Fit scripts: `scripts/coverage_numpyro.py` (numpyro environment),
`scripts/coverage_pymc_marketing.py` (pymc), `scripts/coverage_meridian.py`
(meridian); summary `scripts/coverage_summary.py` (core). One config,
`configs/coverage.yaml`. Library: `mmm_design.dgp` (data from the reference
model, NumPy only) and `mmm_design.coverage` (tasks, data, posterior
summaries), shared by every environment.

## Design

Data from the reference model: geometric adstock started at its stationary
level, Hill saturation with shape 2, weekly channel revenue 20 at the
operating point, mean spend 10, intercept, trend and two yearly Fourier pairs,
Gaussian noise with sd 5, 104 weeks. True carryover in {0.3, 0.5, 0.7} and
true operating point a_bar / K in {0.5, 1, 2} (0.5 is on the convex part of
the curve); three calendars (slow sinusoid, historical AR(1), U1-optimal for
the vague prior); 40 data sets per cell. A task's data depend only on the
config and its index, so every library sees the same data sets.

Each implementation is used as a user would use it:

- our model: NUTS on the reference model, moderate prior, noise sd known;
- PyMC-Marketing: default model and priors (logistic saturation, normalised
  geometric adstock over 12 weeks), the true controls, the default target
  scaling;
- Meridian: national model with default priors (ROI parametrisation, Hill
  slope fixed at 1 by default), the true controls, its own standardisation.

Target: the long-run marginal ROAS at the mean spend. For the libraries it is
computed from each posterior draw with their own model equations (both
adstocks are normalised, so a permanent change of spend moves the adstocked
input by the same amount): the slope of the saturation curve at the mean
input, in original units. For Meridian the reconstruction of its ROI from
the same equations agrees with its `roi_m` to within about 2% on prior draws
(differences from the first weeks of the adstock window).

Reported: coverage of the central 50% and 90% intervals, relative error of
the posterior median, posterior sd against the Cramér-Rao sd at the true
parameters (computed in the summary with `mmm_design.hill_model`), share of
fits with divergences, run time.

## Running

Three sharded runs (they can run together), then one plain run for the
combined summary:

| field | own model | PyMC-Marketing | Meridian |
| --- | --- | --- | --- |
| fit_script | `coverage_numpyro.py` | `coverage_pymc_marketing.py` | `coverage_meridian.py` |
| config | `coverage.yaml` | `coverage.yaml` | `coverage.yaml` |
| env | `numpyro` | `pymc` | `meridian` |
| shards_dir | `results/coverage_numpyro/shards` | `results/coverage_pymc_marketing/shards` | `results/coverage_meridian/shards` |
| summary_script | `coverage_summary.py` | `coverage_summary.py` | `coverage_summary.py` |
| summary_args | `--out results/coverage_numpyro --figures results/coverage_numpyro` | same with `coverage_pymc_marketing` | same with `coverage_meridian` |

Each sharded run writes a partial summary in its own folder, so the three
never touch the same file. When all three have finished: Run experiment with
`coverage_summary.py`, environment `core`, which reads every library's shards
and writes `results/coverage/` and `figures/coverage.pdf`,
`figures/coverage_table.tex`, `figures/coverage_numbers.tex`.

## Pilot (2026-12-01, local, one data set per cell, operating points 0.5 and 2)

Far too small for numbers; only the direction. At the convex operating point
both libraries put the posterior median of the marginal ROAS 10-25% below the
truth with intervals narrower than the Cramér-Rao sd, so their 90% intervals
miss; both default saturation curves are concave and cannot follow the S
shape. Our model is close to nominal there. With carryover 0.7 on the
historical calendar both libraries also underestimate strongly at the concave
point.
