# Allocating a geo experiment across regions

Library: `mmm_design.geo` (conjugate theory) and `mmm_design.geo_model`
(hierarchical Hill model, Laplace posterior). Check: `scripts/geo_design_check.py`,
config `configs/geo_design_check.yaml`, core environment, about 4 minutes.

## Conjugate theory

Region g has log effect beta_g = mu + tau eta_g. An experiment of amplitude
delta_g gives an estimate of beta_g with variance v_g / delta_g^2, so the
posterior precision of mu gains h_g(delta) = delta^2 / (tau^2 delta^2 + v_g)
from region g: convex, then concave, capped at 1 / tau^2.

- Budget linear in the amplitudes (heavy-up spend, spend withheld in a
  go-dark), identical regions, kappa = tau B / sqrt(v): one region if
  kappa <= 1; all regions equally if kappa >= G; exactly kappa regions at
  amplitude sqrt(v) / tau if kappa is an integer; among equal splits the best
  uses the smallest k with k (k + 1) >= kappa^2 (`optimal_region_count`).
  Proofs in the paper; the best equal split is within 2 sqrt(2) / 3 of the
  bound for every kappa on a grid up to 50, and no better design was found
  by multi-start optimisation (numerical).
- Heterogeneous regions: the sum of concave envelopes bounds the gain, and a
  relaxed optimum with every amplitude 0 or past its knee is optimal
  (`envelope_bound`, `allocate_linear`).
- Quadratic cost (symmetric variation priced by lost revenue): water-filling,
  every region takes part when tau > 0 (`allocate_quadratic`).

## Check in the Hill model

20 identical regions, 52 weeks, heavy-up in weeks 30-37, total extra weekly
spend 20 split over k regions, tau in {0.05, 0.15, 0.4, 1}. Shared carryover,
shape and operating point either known or with the moderate prior; Laplace
log posterior variance of the effect level and of the log marginal ROAS of a
typical region, averaged over 64 draws.

Local result:

- Shared parameters known: the theory with the information of one region at
  the actual amplitude matches the model within 3-4% in posterior sd for
  tau up to 0.4, and the best number of regions agrees (2, 3) or is one grid
  step off (8 against 6). At tau = 1 the gap is 12%.
- Shared parameters uncertain: the effect level hardly depends on the
  design; for the marginal ROAS the model wants more regions than the
  theory when pooling is strong (4 against 1 at tau = 0.05) and the
  theory's design loses 21%, 9%, 4% in posterior sd at tau = 0.05, 0.15,
  0.4. Large heavy-ups in few regions push the lift where the unknown
  curvature matters.

Outputs: `results/geo_design_check/geo_design_check.csv`,
`figures/geo_design_check.pdf`, `figures/geo_design_numbers.tex`.

## Running

Actions -> Run experiment: script `geo_design_check.py`, env `core`.
