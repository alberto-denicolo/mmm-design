# Finite-T calendars

Script: `scripts/finite_calendars.py`, config
`configs/finite_calendars.yaml`, outputs in `results/finite_calendars/`,
`figures/finite_period_scan.pdf`, `figures/finite_calendar_shapes.pdf` and
`figures/finite_calendars_table.tex`.

## Setting

Linear one-channel model over a window of T = 104 weeks,
`y_t = Z_t' gamma + theta A_t(alpha) + eps_t`, with Z one of: intercept;
intercept and linear trend; plus 2 or 4 yearly Fourier pairs. Spend before the
window is at its mean. The criterion is the Cramér-Rao bound for
`g = theta / (1 - alpha)` after projecting out Z, computed exactly from the
T x T filter matrices of the adstock and of its derivative in alpha.

Four families of calendars:

1. single sinusoids, all periods from 4 to T weeks, 24 phases;
2. generic calendars with fixed spend variance (projected gradient on the
   sphere, gradients by JAX, 6 random restarts);
3. on/off calendars with spend in {0, cap x mean} and exactly the same budget,
   all periods, flight lengths and offsets, with a minimum flight length;
4. generic calendars with 0 <= spend <= cap x mean and the same budget
   (projected gradient on the box, started from the on/off optima, from the
   fixed-variance optimum and from random points).

## What the first run shows (2026-11-24, CPU, about 45 s)

- The nuisance that binds is the window and the trend, not seasonality: with
  intercept only the best sinusoid has period about T; adding the trend moves
  it to 0.70-0.85 T; Fourier terms only remove narrow bands around 52, 26, 17
  and 13 weeks.
- The fixed-variance optimum is one slow cycle across the window, high at both
  ends and low in the middle (orthogonal to the trend), 86-94% of its power at
  period T; it beats the best sinusoid by 0.4-6%.
- With a cap of 2 x mean, the best generic calendar is itself on/off with two
  switches: on for about a quarter of the window, off for half, on again (or
  the mirror image). The best periodic on/off calendar matches it exactly.
- With a cap of 4 x mean: for alpha >= 0.7 a single 26-week flight is optimal;
  for alpha <= 0.5 three flights about 35 weeks apart, and the generic optimum
  is 4-6% better than the best periodic on/off calendar.
- Minimum flight length (1 or 4 weeks) never binds: optimal flights are long.
- Asymptotic formula versus exact finite T at the best period: within 0.2%
  for alpha <= 0.7 with intercept only, 2% for alpha = 0.9; with the trend the
  gap reaches 15% at alpha = 0.9, where the carryover is long relative to T.

## Caveats

- Local design at known (alpha, theta); linear regime, so the revenue cost of
  going dark is not counted here; see `docs/methods/price_of_information.md`.
- The whole window is designed. In practice the window contains history that
  cannot be changed; designing only the last L weeks is the natural next case.
- Gradient-based optima on the box are local; restarts from several families
  of starting points reduce but do not remove that risk.
