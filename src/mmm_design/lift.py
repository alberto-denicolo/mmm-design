"""How much of a lift test's effect falls inside its measurement window.

Geometric adstock with carryover alpha, effect linear in the adstock. A test
raises spend by the same amount in each of its ``duration`` weeks and the
incremental outcome is measured over those weeks plus ``cooldown`` more. The
capture fraction is the measured incremental outcome divided by the total
one, carryover after the window included; dividing a test's ROI by it gives
the long-run ROI.
"""

import numpy as np


def capture_step(alpha, duration, cooldown=0):
    """Capture fraction of a test with constant extra spend over ``duration`` weeks.

    1 - alpha^(c+1) (1 - alpha^D) / (D (1 - alpha)), D = duration, c = cooldown.
    """
    alpha = np.asarray(alpha, dtype=float)
    d = np.asarray(duration, dtype=float)
    return 1.0 - alpha ** (cooldown + 1) * (1.0 - alpha**d) / (d * (1.0 - alpha))


def capture_pulse(alpha, duration, cooldown=0):
    """Capture fraction when all the extra spend falls in the first week."""
    return 1.0 - np.asarray(alpha, dtype=float) ** (np.asarray(duration) + cooldown)


def meridian_capture(duration, alpha=0.5, max_lag=8):
    """Capture proportion used by Meridian's duration adjustment (geometric decay).

    Share of the adstock weights alpha^s, s = 0..max_lag, that falls in the
    first ``duration`` weeks, as in Meridian's documentation; defaults are
    Meridian's (alpha 0.5, max_lag 8).
    """
    weights = alpha ** np.arange(max_lag + 1)
    total = weights.sum()
    if duration <= max_lag + 1:
        return float(weights[:duration].sum() / total)
    extra = alpha ** np.arange(max_lag + 1, duration)
    return float((total + extra.sum()) / total)


def simulated_capture(alpha, duration, cooldown=0, horizon=2000):
    """Capture fraction by direct simulation of the adstock, for checks."""
    extra = np.zeros(horizon)
    extra[:duration] = 1.0
    adstock = np.zeros(horizon)
    level = 0.0
    for t in range(horizon):
        level = alpha * level + extra[t]
        adstock[t] = level
    return adstock[: duration + cooldown].sum() / adstock.sum()
