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
- Started the C-I draft on Overleaf (article class for now). Status of each
  statement is tagged in the draft; numerical checks live in
  `tests/test_spectral.py` and run in CI.
- Proposition (slow variation): proof strategy via Cauchy-Schwarz and
  |H(omega)| <= H(0); infimum 1/V of the c-criterion not attained.
- Conjecture (boundary): with omega >= omega_min the one-point design at
  omega_min is c-optimal; equivalence-theorem inequality holds on a grid.
- Conjecture (Hill): reduces to {1, sigma, sigma', z sigma'} being a Chebyshev
  system; reduced determinant positive on all sampled ordered 4-tuples.
- Novelty risk found: frequency-domain optimal input design (Mehra 1974,
  survey Pronzato 2008) and least-costly experiments (Bombois et al. 2006).
