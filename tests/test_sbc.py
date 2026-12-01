import numpy as np
import pytest

from mmm_design.sbc import (
    central_coverage,
    chi2_uniformity,
    ecdf_band,
    ecdf_test,
    rank_statistic,
    thin,
)


def test_rank_counts_draws_below_and_breaks_ties():
    rng = np.random.default_rng(0)
    assert rank_statistic(2.5, [1, 2, 3, 4], rng) == 2
    ranks = {rank_statistic(2.0, [1, 2, 2, 3], rng) for _ in range(200)}
    assert ranks == {1, 2, 3}


def test_rank_of_exact_posterior_draws_is_uniform():
    # Normal-normal model: prior N(0,1), one observation with sd 1, so the
    # posterior is N(y/2, 1/2); ranks of the prior draw must be uniform.
    rng = np.random.default_rng(1)
    ranks = []
    for _ in range(2000):
        theta = rng.normal()
        y = theta + rng.normal()
        post = y / 2 + np.sqrt(0.5) * rng.normal(size=49)
        ranks.append(rank_statistic(theta, post, rng))
    assert chi2_uniformity(ranks, 49) > 0.001
    assert ecdf_test(ranks, 49)


def test_overconfident_posterior_fails():
    rng = np.random.default_rng(2)
    ranks = []
    for _ in range(500):
        theta = rng.normal()
        y = theta + rng.normal()
        post = y / 2 + 0.3 * rng.normal(size=49)  # sd too small
        ranks.append(rank_statistic(theta, post, rng))
    assert not ecdf_test(ranks, 49)
    assert chi2_uniformity(ranks, 49) < 1e-6
    assert central_coverage(ranks, 49, 0.9) < 0.8


def test_band_has_its_nominal_joint_coverage():
    rng = np.random.default_rng(3)
    z, _, lower, upper = ecdf_band(100, 49, alpha=0.1, sims=2000, seed=4)
    inside = 0
    for _ in range(1000):
        r = rng.integers(0, 50, 100)
        c = np.searchsorted(np.sort((r + 0.5) / 50), z, side="right")
        inside += np.all((c >= lower) & (c <= upper))
    assert inside / 1000 == pytest.approx(0.9, abs=0.035)


def test_coverage_of_uniform_ranks_matches_level():
    rng = np.random.default_rng(5)
    ranks = rng.integers(0, 100, 20000)
    assert central_coverage(ranks, 99, 0.5) == pytest.approx(0.5, abs=0.015)


def test_thin_keeps_first_and_last():
    out = thin(np.arange(1000), 100)
    assert len(out) == 100 and out[0] == 0 and out[-1] == 999
