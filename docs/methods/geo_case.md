# Geo case study

Scripts: `scripts/geo_case_fit.py` (meridian environment) and
`scripts/geo_case_study.py` (core environment); config `configs/geo_case.yaml`;
data `data/external/meridian/geo_media.csv` (Meridian's geo sample data,
20 regions, 156 weeks, four channels).

## Meridian fit

Meridian's geo model with default priors: log-normal region media effects,
eta_m ~ HalfNormal(1), so tau = eta_m. Saved per channel in
`results/geo_case/meridian_fit.csv`: quantiles of eta_m, ROI, national
marginal ROI and its log, carryover and half-saturation.

## Design

- Region noise: residual sd of weekly revenue after trend, two Fourier
  pairs, the two controls and current and lagged spend of all channels.
- Information of a heavy-up of amplitude delta about the log effect of
  region g: delta^2 / v_g, v_g = sigma_g^2 / (theta^2 |P a|^2), theta =
  mROI (1 - alpha), a the adstock path of a unit heavy-up of 6 weeks plus 2
  weeks of measurement after 156 weeks of history, P the projection off
  the nuisance terms of the whole series.
- Budgets: 25%, 50%, 100% of the channel's spend over the test; a region's
  spend may at most triple.
- Designs: best under the conjugate theory (`allocate_linear` with caps and
  the envelope bound), the same percentage in every region, GeoX-like
  (random half of the regions in four size strata, same percentage;
  average over 200 draws).
- Benchmark: 50 regions, log-normal sizes, noise ~ size^0.5, budget 10%,
  tau in {0.05, 0.25, 0.5}; conjugate theory and Laplace in the hierarchical
  Hill model (`mmm_design.geo_model`) with shared shape known or uncertain.

Outputs: `results/geo_case/geo_case_study.csv`, `geo_case_hill.csv`,
`figures/geo_case_table.tex`, `figures/geo_case_numbers.tex`,
`figures/geo_case_allocations.pdf`, `figures/geo_case_benchmark.pdf`.

## Running

1. Actions -> Run experiment: script `geo_case_fit.py`, env `meridian`.
2. Then Actions -> Run experiment: script `geo_case_study.py`, env `core`
   (it reads the fit committed by step 1).

## Local result (Meridian pilot fit, 2 chains of 200 draws)

- tau (median eta_m): 0.49, 0.46, 0.30, 0.05 for channels 0-3.
- Region noise is proportional to size in these data (slope 0.97 on the log
  scale), so the best design fills the quietest, smallest regions to the
  cap: 6, 9, 14 regions for budgets of 25%, 50%, 100%, the same regions for
  every channel; caps bind before any knee, so tau does not matter.
- At 50%: 5-7 times the precision gain of the same-% design, 2.3-2.7 times
  that of the GeoX-like design, at least 97% of the envelope bound.
- The posterior sd of the log effect of a typical region falls only by
  3-5% (50%) and 5-8% (100%): Meridian's posterior already has sd about 0.1.
- Benchmark: in the Hill model with the shape known the best design cuts the
  posterior sd of the marginal ROAS by 27-37% against the same-% design;
  with the shape uncertain by 16-20%, and the GeoX-like design does as well
  at small tau.
