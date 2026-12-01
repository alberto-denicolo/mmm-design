"""Simulation-based calibration checking: ranks, uniformity tests, coverage.

Only NumPy and SciPy, so that results from any inference library can be
summarised in the core environment. Ranks follow Talts et al.: for a prior
draw theta and posterior draws theta_1..theta_L of the data simulated from
it, the rank of a test quantity is the number of posterior draws below the
prior draw, an integer in 0..L that is uniform when the posterior is right.
The simultaneous ECDF band follows the simulation method of Sailynoja,
Burkner and Vehtari.
"""

import numpy as np
from scipy import stats


def rank_statistic(true_value, draws, rng):
    """Rank of ``true_value`` among ``draws``; ties are broken at random."""
    draws = np.asarray(draws)
    below = int(np.sum(draws < true_value))
    ties = int(np.sum(draws == true_value))
    return below + int(rng.integers(0, ties + 1))


def thin(draws, size):
    """``size`` equally spaced draws, to weaken autocorrelation before ranking."""
    draws = np.asarray(draws)
    idx = np.linspace(0, len(draws) - 1, size).round().astype(int)
    return draws[idx]


def _evaluation_points(max_rank, n_points):
    # Interior points of (0, 1) at which the ECDF of the scaled ranks
    # (r + 0.5) / (L + 1) is compared with its uniform expectation.
    z = np.arange(1, n_points) / n_points
    scaled = (np.arange(max_rank + 1) + 0.5) / (max_rank + 1)
    p = np.searchsorted(scaled, z, side="right") / (max_rank + 1)
    return z, p


def _counts(ranks, max_rank, z):
    scaled = (np.asarray(ranks) + 0.5) / (max_rank + 1)
    return np.searchsorted(np.sort(scaled), z, side="right")


def ecdf_band(n, max_rank, alpha=0.05, n_points=None, sims=2000, seed=0):
    """Simultaneous 1 - alpha band for the ECDF counts of n uniform ranks.

    Returns (z, expected, lower, upper): evaluation points, expected count and
    the band on the count of scaled ranks at or below each point. The
    pointwise level is lowered until the band holds jointly for a fraction
    1 - alpha of simulated uniform samples.
    """
    n_points = n_points or min(max_rank + 1, n)
    z, p = _evaluation_points(max_rank, n_points)
    rng = np.random.default_rng(seed)
    worst = np.empty(sims)
    for s in range(sims):
        c = _counts(rng.integers(0, max_rank + 1, n), max_rank, z)
        tail = np.minimum(stats.binom.cdf(c, n, p), stats.binom.sf(c - 1, n, p))
        worst[s] = np.min(2 * tail)
    gamma = np.quantile(worst, alpha)
    lower = stats.binom.ppf(gamma / 2, n, p)
    upper = stats.binom.isf(gamma / 2, n, p)
    return z, n * p, lower, upper


def ecdf_test(ranks, max_rank, alpha=0.05, **kwargs):
    """True if the ECDF of the ranks stays inside the simultaneous band."""
    z, _, lower, upper = ecdf_band(len(ranks), max_rank, alpha, **kwargs)
    c = _counts(ranks, max_rank, z)
    return bool(np.all((c >= lower) & (c <= upper)))


def chi2_uniformity(ranks, max_rank, bins=10):
    """Chi-squared p-value of the binned ranks against uniformity.

    Bins are formed on the scaled ranks, so when L + 1 is not a multiple of
    ``bins`` the expected counts are computed exactly rather than assumed equal.
    """
    edges = np.linspace(0, 1, bins + 1)
    scaled = (np.arange(max_rank + 1) + 0.5) / (max_rank + 1)
    expected = np.histogram(scaled, edges)[0] / (max_rank + 1) * len(ranks)
    observed = np.histogram((np.asarray(ranks) + 0.5) / (max_rank + 1), edges)[0]
    return float(stats.chisquare(observed, expected).pvalue)


def central_coverage(ranks, max_rank, level):
    """Share of prior draws inside the central ``level`` posterior interval.

    Read off the ranks: the prior draw is inside when its scaled rank lies in
    ((1 - level) / 2, (1 + level) / 2).
    """
    u = (np.asarray(ranks) + 0.5) / (max_rank + 1)
    return float(np.mean((u > (1 - level) / 2) & (u < (1 + level) / 2)))
