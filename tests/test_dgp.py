import numpy as np
import pytest

from mmm_design.dgp import (
    adstock,
    hill_slope,
    long_run_marginal_roas,
    natural_parameters,
    simulate,
)
from mmm_design.finite import nuisance_matrix


def test_adstock_and_marginal_roas_match_the_jax_model():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from mmm_design import hill_model

    x = np.random.default_rng(0).uniform(5, 15, 52)
    np.testing.assert_allclose(
        adstock(x, 0.6, 10.0), hill_model.adstock(x, 0.6, 10.0), rtol=1e-12
    )
    params = hill_model.parameters_from_operating_point(0.6, 2.0, 0.7, 10.0, 20.0)
    assert long_run_marginal_roas(0.6, 2.0, 0.7, 20.0, 10.0) == pytest.approx(
        float(hill_model.marginal_roas(params, 10.0)), rel=1e-10
    )


def test_hill_slope_is_the_derivative():
    a, h = 1.3, 1e-6
    from mmm_design.dgp import hill

    fd = (hill(a + h, 0.9, 2.5) - hill(a - h, 0.9, 2.5)) / (2 * h)
    assert hill_slope(a, 0.9, 2.5) == pytest.approx(fd, rel=1e-7)


def test_constant_spend_gives_constant_channel_revenue():
    z = nuisance_matrix(104, True, 2)
    gamma = np.zeros(z.shape[1])
    y = simulate(
        np.full(104, 10.0), 0.5, 2.0, 1.0, 20.0, z, gamma, 0.0, np.random.default_rng(1)
    )
    np.testing.assert_allclose(y, 20.0)
    beta, half_sat, _, _ = natural_parameters(0.5, 2.0, 1.0, 20.0, 10.0)
    assert half_sat == pytest.approx(20.0) and beta == pytest.approx(40.0)
