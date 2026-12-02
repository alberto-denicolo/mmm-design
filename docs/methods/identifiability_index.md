# Identifiability index of a spend history

Scripts: `scripts/identifiability_index.py` (core environment) and
`scripts/channel_score_meridian.py` (meridian environment); one config,
`configs/identifiability_index.yaml`. Library: `mmm_design.identifiability`.
Data: `data/external/` (see its README for sources, commits and licences).

## Definition

Every channel's spend is divided by its mean. In the multichannel Hill model
(all (beta, K, s, alpha) unknown; intercept, trend, two Fourier pairs and the
dataset's controls profiled out), V_c(x) is the Cramer-Rao variance of the
long-run marginal ROAS of channel c over its square. The index of channel c is

    exp( E_prior log V_c(history) - E_prior log V_c(best) ),

where "best" replaces channel c's history with the calendar that minimises
E_prior log V_c with the same mean and 0 <= spend <= max(2, historical max),
the other channels kept as they were. Its square root is how many times the
bound on the sd of the ROAS would shrink with the best calendar. V_c equals
(sigma / beta_c)^2 times a function of the spend, the nuisance and the
(K, s, alpha) of all channels, so the index does not depend on effect sizes or
on the noise; the module computes it with beta set by the operating point and
sigma = 1, and `tests/test_identifiability.py` checks the invariance.

Prior: the moderate prior of the pseudo-Bayesian study, drawn independently
for every channel (the vague prior as a check). Best calendars from 32 draws,
projected gradient from the history and three random starts, 1000 iterations;
index on 400 fresh draws. A local run with 300 iterations gives indices within
3% of the run with 1000.

## Meridian's channel calibration score

`channel_score_meridian.py` fits each dataset with Meridian's national model
and default priors, spend used as media, the same nuisance as controls (the
intercept dropped), and runs Meridian's `ModelReviewer`. It records the
channel calibration score and its inputs: posterior mean ROI and spend share,
the ratio of the posterior to the prior relative width of the ROI, and the
largest correlation with a control. When its CSV is in
`results/identifiability_index/`, the index script adds the score and the
width ratio to the table.

Outputs: `results/identifiability_index/identifiability_index.csv`,
`best_calendars.npz`, `channel_score_meridian.csv`,
`figures/identifiability_table.tex`, `figures/identifiability_numbers.tex`,
`figures/identifiability_calendars.pdf`.

## Running

1. Actions -> Run experiment: script `channel_score_meridian.py`, env
   `meridian`.
2. Then Actions -> Run experiment: script `identifiability_index.py`, env
   `core`.

## Local result

- Index (moderate prior) from 2.0 to 18.2. Meridian's example 9.2-18.2: spend
  within about 30% of its mean and uncorrelated from week to week. Robyn
  2.0-4.8: bursty spend, off in about half of the weeks; search, rarely off,
  is the exception. PyMC-Marketing 3.8 and 6.5: x2 is the most variable
  channel in the table but its spend comes in one-week spikes.
- Best calendars hold spend at the cap or low for several weeks.
- Meridian's scores (preliminary fit, 2 chains of 200 draws) are 86-96 for
  every channel, so nothing is recommended for calibration, although on
  Meridian's own example the posterior width of the ROI is 0.84-0.91 of the
  prior's.

The benchmark of Heusch (2026) is not included: see `data/external/README.md`.
