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
- Started the C-I draft on Overleaf (article class for now). Status of each
  statement is tagged in the draft; numerical checks live in
  `tests/test_spectral.py` and run in CI.
- C-I draft v2: proofs drafted for every statement, to be verified by hand.
  Closed form Psi(V delta_omega) = (D(omega) / ((1 - alpha)^2 cos(omega/2)))^2 / V,
  independent of theta; the boundary conjecture is now a theorem (unique
  optimum at the lowest admissible frequency, any closed design region).
  Exact 1/T correction -(2 pi f_x(0) / T) c c' of the expected information.
  Hill: Chebyshev property via Rolle and the monotonicity of sinh(z) + z.

## Week of 2026-11-24

- C0.3 (decision point): C-I partially known (input design in system
  identification); repositioned, core unchanged. C-II and C-III first pass
  only. Note in `docs/novelty/C0.3-novelty.md`.
- C-I draft v3: new introduction and related work; Proposition on the
  carryover target (interior optimum in closed form).
- Tests: Hypothesis deadline disabled in `tests/conftest.py` after one
  unreproducible failure, most likely a timing deadline. 70 tests pass,
  including a stress run with 3000-5000 examples per property.
- C2.2 (new version, finite T): `src/mmm_design/finite.py`,
  `scripts/c22_finite_calendars.py`, notes in
  `docs/methods/c22_finite_calendars.md`. Optimal 104-week calendar for the
  long-run ROAS: one slow cycle across the window; with a 2 x mean cap, on /
  off / on with about half the window dark. Window and trend bind, not
  seasonality.
- New workflow `Run experiment` (Actions tab): runs a script and commits
  results/ and figures/ with a commit message typed at launch.
