"""Helpers shared by the design optimisers."""

import numpy as np


def project_to_budget(x, mean, cap, iterations=70):
    """Closest calendar with the given mean and 0 <= x <= cap (Euclidean).

    The projection onto {mean(x) = mean, 0 <= x <= cap} shifts x by a constant
    and clips; the shift is found by bisection.
    """
    x = np.asarray(x, dtype=float)
    lo, hi = -x.max(), cap - x.min()
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if np.clip(x + mid, 0.0, cap).mean() > mean:
            hi = mid
        else:
            lo = mid
    return np.clip(x + 0.5 * (lo + hi), 0.0, cap)
