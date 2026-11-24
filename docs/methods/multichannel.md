# Several channels

Script: `scripts/multichannel.py`, config `configs/multichannel.yaml`, outputs
in `results/multichannel/`, `figures/multichannel.pdf`,
`figures/multichannel_table.tex` and `figures/multichannel_numbers.tex`.
Library: `mmm_design.multichannel`.

## Correlated historical spend

Asymptotic information with a common AR(1) spend spectrum and constant
coherence rho between two channels. With equal carryover the variance of each
long-run ROAS is multiplied by exactly `1 / (1 - rho^2)`, whatever the effect
sizes (paper, Section 3). With different carryovers the inflation is smaller:
the channels respond differently at different frequencies.

## Joint calendars

T = 104 weeks, trend and two Fourier pairs, unit spend variance per channel.
Designs compared:

- same frequency for all channels, phases spread (including quadrature for two
  channels);
- one sinusoid per channel at periods T, T/3, T/5, in both orders;
- the joint optimum of `sum_c log Var(g_c)` over all calendars (projected
  gradient, JAX, restarts).

Efficiency of a channel = its variance when alone with its own optimal
calendar / its variance in the joint calendar.

## What the first run shows (2026-11-24, CPU, about 25 s)

- Channels at one frequency are not separated: efficiency at most a few per
  cent. Phases do not help, because a deterministic calendar has a rank-one
  cross-spectral matrix at each frequency (paper, Proposition on the rank).
- The joint optimum puts each channel at its own frequency (periods about
  104, 35 and 21 weeks for three channels) and gives the slowest one to the
  largest carryover, as the assignment theorem predicts in the asymptotic
  setting.
- Product of efficiencies of the joint optimum: about 0.95 for two channels
  with alpha 0.3 / 0.7, 0.90 for two channels with alpha 0.5, 0.77 for three
  channels; the price of measuring several channels at once is moderate.

## Caveats

- Linear regime, local design at the true parameters, fixed spend variance per
  channel; no revenue cost and no non-negativity yet for several channels.
- Gradient optima with restarts are local.
