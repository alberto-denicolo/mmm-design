# Log

## Week of 2026-11-23

- Repository layout, core package with NumPy adstock and Hill transforms,
  experiment metadata helper.
- Lock files for the core package and for the PyMC, NumPyro and Meridian
  stacks, resolved with uv for all platforms. Smoke scripts for the three
  stacks ran on Linux (CPU), Python 3.12.13: PyMC-Marketing 1.5.0 quickstart,
  NumPyro 0.22.0, Meridian 2.2.1.
- Literature table of 20 works in `docs/literature/`, with BibTeX for Zotero.
  Rows marked "abstract" still need checking against the full text. The
  PyMC-Marketing lift-test likelihood ignores the adstock time path of the
  test.
- First paper draft (Overleaf). Proofs drafted for every statement, to be
  verified by hand; numerical checks in `tests/test_spectral.py`. Closed form
  of the single-frequency criterion, independent of the effect size; unique
  optimum at the lowest admissible frequency; exact 1/T correction of the
  expected information; Chebyshev property of the Hill derivatives.

## Week of 2026-11-24

- Novelty check (`docs/notes/novelty.md`): the framework is classical in input
  design for system identification; the MMM-specific results were not found.
  Introduction and related work rewritten accordingly.
- Interior closed-form optimum when the target is the carryover alone.
- Finite-T calendars (`docs/methods/finite_calendars.md`): window and trend
  bind, not seasonality; the optimal 104-week calendar is one slow cycle, and
  with a cap of twice the mean it is on / off / on.
- Workflow `Run experiment` (Actions tab): runs a script and commits
  `results/` and `figures/` with a message typed at launch.
- Removed internal step codes from file names and documents.
- Price of information (`docs/methods/price_of_information.md`): closed-form
  frontier with known response shape; with unknown shape, two-level calendars
  fail and optimised multi-level calendars dominate.
- Several channels (`docs/methods/multichannel.md`): information from the
  cross-spectral matrix of the spends; exact inflation 1 / (1 - rho^2) for
  correlated channels with equal carryover; channels at one frequency are not
  identified whatever the phases; jointly optimal calendars give each channel
  its own frequency, the slowest to the largest carryover.
- Second paper started. Novelty check completed for it
  (`docs/notes/novelty.md`): Meridian already adjusts experiment priors for
  test duration and scores channels for calibration, so those two parts are
  repositioned.
- Exact Fisher information of the Hill model moved to
  `mmm_design.hill_model`, shared by the price-of-information and design
  scripts (results unchanged).
- Pseudo-Bayesian calendars (`docs/methods/pseudo_bayes_design.md`):
  expected log relative variance of the marginal ROAS under three priors;
  gains over the local design grow with prior vagueness, mostly in the tail.
- Fully Bayesian criteria (`docs/methods/bayes_design.md`): Laplace
  preposterior variance of the marginal ROAS and expected information gain by
  nested Monte Carlo with Laplace-t importance sampling, on the calendars of
  the pseudo-Bayesian study and shrunk versions of two of them. The two
  criteria mostly agree; they part ways for weakly varying calendars, where
  the Cramér-Rao criterion diverges and the Bayesian one stays bounded.
- `relative_variance` in `mmm_design.hill_model` now goes through the QR
  factor of the Jacobian (same values up to rounding, no negative variances
  for nearly flat calendars).
- Laplace against NUTS (`docs/methods/laplace_check.md`), in the numpyro
  environment; `Run experiment` now has an environment choice.
- Calendars optimal for the Laplace criterion
  (`docs/methods/bayes_optimal_calendars.md`), with the gradient through the
  posterior mode by implicit differentiation. Clear gain over the
  U1-optimal calendars only under the tight prior.
- Simulation-based calibration (`docs/methods/sbc_numpyro.md`): library
  `mmm_design.sbc`, NUTS on our own model for five calendars and two priors,
  run as ten parallel jobs with the new "Run sharded experiment" workflow. A
  local run with 40 replications per cell rejects 2 of 60 uniformity tests
  (chance level); divergences concentrate on the low-amplitude calendar under
  the vague prior.

## Week of 2026-11-29

- Price of information (first paper): interpolated loss at the target
  precision, finer penalty grid, sensitivity of the historical calendar to its
  random path (20 realisations), closed-form asymptotic sd inflation as a
  macro, test of the inflation formula, figure titles. `Run experiment`
  accepts several scripts so that one job regenerates a whole paper from one
  commit.
- Simulation-based calibration of PyMC-Marketing and Meridian
  (`docs/methods/sbc_libraries.md`): each library's model with its scale
  fixed (checks the sampler) and its default pipeline with the scale
  recomputed from the data (checks what the data-dependent prior does),
  compared on the original scale. Local pilots: samplers near calibrated,
  divergences driven by the calendar; default priors put almost no mass on
  data that the default scaling leaves unchanged; the default pipeline biases
  PyMC-Marketing's marginal effect of spend but not Meridian's ROI.
- Calendars of the design study are loaded by `mmm_design.calendars`, shared
  by every environment.
- Coverage study (`docs/methods/coverage.md`): our model, PyMC-Marketing and
  Meridian fitted with their defaults to the same data from the reference
  model on a grid of true carryover and operating point; coverage, error and
  posterior sd against the Cramér-Rao bound. A one-replication pilot points to
  undercoverage of both libraries on the convex part of the curve, where their
  default saturation curves cannot bend.
- Lift tests against demand-driven spend (`docs/methods/lift_tests.md`):
  closed-form share of a constant-spend lift test's effect that falls inside
  its window (`mmm_design.lift`), compared with Meridian's default duration
  adjustment, which uses the share of a single pulse and under-corrects
  sustained tests; Monte Carlo of the residual bias of an MMM combined with a
  lift test, against test length, for pro- and counter-cyclical budgets.
- Identifiability index (`docs/methods/identifiability_index.md`): inverse
  pseudo-Bayesian c-efficiency of each channel's spend history against the
  best calendar with the same budget and range, in the multichannel Hill
  model; free of effect sizes and noise. Computed on the example datasets of
  PyMC-Marketing, Robyn and Meridian (copied to `data/external/`), and
  compared with Meridian's channel calibration score on the same data.
- Geo experiments (`docs/methods/geo_design.md`): conjugate theory of how
  many regions a heavy-up or go-dark should use when region effects are
  pooled (`mmm_design.geo`), with proofs drafted in paper 3; check in a
  hierarchical Hill model (`mmm_design.geo_model`): the theory holds when the
  shared shape is known, and understates the number of regions when it must
  be learnt too.
- Geo case study (`docs/methods/geo_case.md`): Meridian's geo model fitted
  to its geo sample data for the spread of the region effects; best heavy-up
  allocation with amplitude caps against same-percentage and GeoX-like
  designs; 50-region benchmark checked in the hierarchical Hill model.
- Library 0.1.0: public API in `mmm_design.api` (`fisher_information`,
  `identifiability_index`, `optimal_flighting`, `price_of_information`,
  `ChannelPrior`), MkDocs site, coverage 98% with a 90% floor in CI, release
  workflow with PyPI trusted publishing.
- Data pipeline (`pipeline/README.md`): dbt on DuckDB over the example
  datasets of PyMC-Marketing, Robyn and Meridian; staging, long-format
  intermediate tables, marts with spend descriptors and the identifiability
  index computed by mmm-design inside a dbt Python model; 44 nodes, every test
  passes, rebuilt from scratch in under a minute; marts exported to
  `results/pipeline/`.
- Web service (`service/README.md`): FastAPI endpoints for the index, the
  recommended calendar and the Fisher information, with input validation;
  Streamlit interface on the same code; Docker image built, started and
  queried by the Service workflow and published to the GitHub Container
  Registry.
