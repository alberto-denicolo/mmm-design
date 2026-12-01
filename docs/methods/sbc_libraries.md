# Simulation-based calibration of PyMC-Marketing and Meridian

Fit scripts: `scripts/sbc_pymc_marketing.py` (pymc environment) and
`scripts/sbc_meridian.py` (meridian environment), configs
`configs/sbc_pymc_marketing.yaml`, `configs/sbc_meridian.yaml` and the
`*_rescaled.yaml` variants. Summary: `scripts/sbc_summary.py` (core
environment). Calendars come from `mmm_design.calendars`, shared by every
environment.

## Why the default pipelines are not a fixed generative model

Both libraries rescale the outcome with statistics of the data before
fitting. PyMC-Marketing divides the target by its signed maximum by default
(`DataDerivedScaling(method="max")`; a `FixedScaling` option exists).
Meridian divides the KPI by population and standardises it with its own
sample mean and standard deviation. Priors are stated on the rescaled
outcome, so on the original scale the default pipeline uses a prior that
depends on the data (a known point in general: Gelman et al. 2008). Data
simulated from a library's model and passed through its fitting function are
analysed under a different prior from the one they came from, and SBC of the
default pipeline can fail with an exact sampler. How much depends on how much
the prior matters for each quantity.

## What is checked

The computation. Each model is built once per calendar with the scale fixed.
Each replication draws parameters and a scaled outcome from the library's own
model (PyMC's prior predictive; for Meridian, the joint distribution its
sampler conditions on) and gives that outcome to the sampler unchanged:

- PyMC-Marketing: `pm.set_data` on the target data container, target scale
  fixed (equivalent to `FixedScaling`).
- Meridian: the cached `kpi_scaled` of the model context is replaced and the
  sampler's pinned distributions are dropped so they are rebuilt from it.
  This touches private attributes of Meridian 2.2.1 and must be re-checked
  when the version changes.

The `*_rescaled.yaml` configs run the default pipeline instead (scale
recomputed from each data set; for Meridian a new model is built on the KPI
in original units), on the slow sinusoid only, to measure how far it is from
calibrated. Prior and posterior draws are compared on the original scale of
the outcome (each with its own scale): otherwise the ranks would move with
the change of units alone. A first version compared them on the scaled
outcome and rejected almost every test; that was the change of units, not a
calibration failure.

## Preliminary results (2026-11-29, local, 20 replications per calendar; 40 for the rescaled runs)

- Computation: PyMC-Marketing rejects 4 of 60 tests, Meridian 4 of 55, near
  chance level. Divergences depend on the calendar in both: 0% (PyMC-Marketing)
  and 5% (Meridian) of the fits on the slow sinusoid, 90% for both at
  amplitude 0.05.
- Default priors against default scaling: the maximum of the simulated scaled
  target under PyMC-Marketing's priors has median 6.8 (1 after scaling; 3% of
  draws between 0.5 and 2); the standardised KPI simulated under Meridian's
  priors has sd with median 11.7 (1 after standardisation).
- Default pipelines on the original scale: PyMC-Marketing rejects the
  saturation coefficient and the marginal effect of spend (ranks shifted low:
  the posterior overstates the effect); Meridian rejects nothing (its ROI prior
  is on the original scale, the other parameters are pinned by the data).
- Memory: Meridian grows by about 70 MB per fit unless JAX caches are cleared
  after each fit (done in the script); PyMC by about 10 MB per fit.

Models: PyMC-Marketing's default MMM (geometric adstock over 12 weeks,
normalised; logistic saturation; two yearly Fourier pairs; a linear trend
control; default priors; PyMC NUTS, 2 chains of 500 + 500, target acceptance
0.9). Meridian's national model with default priors (ROI parametrisation;
adstock and Hill with default settings; one knot), one channel and five
controls (trend and two Fourier pairs); Meridian's windowed adaptive NUTS, 2
chains, 500 adaptation, 200 burn-in and 500 kept draws.

Test quantities: every scalar parameter that enters the likelihood, the
log-likelihood of the data, and a headline quantity: for PyMC-Marketing the
long-run marginal effect of spend at its mean (derivative of the logistic
saturation, the adstock being normalised), for Meridian the ROI parameter.

## Running

Actions -> Run sharded experiment:

| field | PyMC-Marketing | Meridian |
| --- | --- | --- |
| fit_script | `sbc_pymc_marketing.py` | `sbc_meridian.py` |
| config | `sbc_pymc_marketing.yaml` | `sbc_meridian.yaml` |
| env | `pymc` | `meridian` |
| shards_dir | `results/sbc_pymc_marketing/shards` | `results/sbc_meridian/shards` |
| summary_script | `sbc_summary.py` | `sbc_summary.py` |
| summary_args | `--out results/sbc_pymc_marketing --stem sbc_pymc_marketing --prefix SbcPymc --headline g_m` | `--out results/sbc_meridian --stem sbc_meridian --prefix SbcMeridian --headline roi_m` |

For the rescaled variants use the `*_rescaled.yaml` config, shards dir
`results/sbc_<library>_rescaled/shards`, and in the summary arguments the
same folder name, stem `sbc_<library>_rescaled` and prefix
`SbcPymcRescaled` or `SbcMeridianRescaled`.

Measured on one CPU core: about 5 s per PyMC-Marketing fit and 12.5 s per
Meridian fit (each Meridian fit recompiles its sampler).
