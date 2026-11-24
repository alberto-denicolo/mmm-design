# Log

## Week of 2026-11-23

- C0.1: repository layout, core package with NumPy adstock and Hill
  transforms, experiment metadata helper.
- Lock files for the core package and for the PyMC, NumPyro and Meridian
  stacks, resolved with uv for all platforms.
- Smoke scripts for the three stacks; all three ran on Linux (CPU), Python 3.12.13:
  PyMC-Marketing 1.5.0 quickstart, NumPyro 0.22.0, Meridian 2.2.1.
- C0.2: literature table of 20 works in `docs/literature/`, with BibTeX for
  Zotero. Rows marked "abstract" still need checking against the full text.
- Note for C0.2: the PyMC-Marketing lift-test likelihood ignores the adstock
  time path of the test, which is the question of C3.4.
- Note for C2.1: in the linear model the c-criterion for g = theta / (1 - alpha)
  is minimised as omega -> 0+ (checked numerically for alpha in
  {0.3, 0.5, 0.7, 0.9}); the design problem needs a lower frequency bound or
  explicit trend and seasonality nuisance terms.
