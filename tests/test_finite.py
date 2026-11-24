import numpy as np
import pytest

from mmm_design.finite import (
    information_finite,
    nuisance_matrix,
    onoff_calendar,
    roas_variance_finite,
    score_columns,
    sinusoid_calendar,
)
from mmm_design.spectral import one_point_criterion
from mmm_design.transforms import geometric_adstock


def test_score_columns_match_adstock_and_finite_difference():
    rng = np.random.default_rng(0)
    u = rng.normal(size=60)
    alpha, theta, h = 0.6, 1.7, 1e-6
    cols = score_columns(u, alpha, theta)
    np.testing.assert_allclose(cols[:, 0], geometric_adstock(u, alpha), rtol=1e-12)
    fd = (geometric_adstock(u, alpha + h) - geometric_adstock(u, alpha - h)) / (2 * h)
    np.testing.assert_allclose(cols[:, 1], theta * fd, rtol=1e-6, atol=1e-8)


def test_constant_deviation_carries_no_information():
    # Proposition constant, finite-T version: u = 0 gives a zero matrix
    info = information_finite(np.zeros(52), 0.5, 1.0, nuisance_matrix(52))
    np.testing.assert_allclose(info, 0.0, atol=1e-12)


@pytest.mark.parametrize("alpha", [0.3, 0.6])
def test_finite_variance_approaches_one_point_formula(alpha):
    # Long window, intercept only, sinusoid at a fixed frequency: T * V * Var
    # should approach Psi_1(omega) of Theorem one-point.
    period = 26.0
    omega = 2 * np.pi / period
    n = 52 * 40
    u = sinusoid_calendar(n, period)
    var = roas_variance_finite(u, alpha, 1.3, nuisance_matrix(n, trend=False))
    scaled = n * np.mean(u**2) * var
    assert scaled == pytest.approx(one_point_criterion(omega, alpha), rel=1e-2)


def test_nuisance_regressors_only_remove_information():
    rng = np.random.default_rng(1)
    u = rng.normal(size=104)
    small = roas_variance_finite(u, 0.5, 1.0, nuisance_matrix(104, trend=False))
    large = roas_variance_finite(u, 0.5, 1.0, nuisance_matrix(104, n_fourier=3))
    assert large >= small


def test_onoff_calendar_levels_and_budget():
    x = onoff_calendar(104, period=8, on_weeks=4, level=2.0)
    assert set(np.unique(x)) == {0.0, 2.0}
    assert x.sum() == 104
    with pytest.raises(ValueError):
        onoff_calendar(104, period=4, on_weeks=0)
