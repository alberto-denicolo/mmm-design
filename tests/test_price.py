import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mmm_design.price import (
    frontier_constant,
    hill_derivatives,
    inflection_point,
    quadratic_revenue_change,
    revenue_change,
)
from mmm_design.spectral import one_point_criterion
from mmm_design.transforms import geometric_adstock, hill


@given(
    a=st.floats(min_value=0.05, max_value=20.0),
    half_sat=st.floats(min_value=0.2, max_value=5.0),
    shape=st.floats(min_value=0.5, max_value=5.0),
)
def test_hill_derivatives_match_finite_differences(a, half_sat, shape):
    h = 1e-5 * a
    s_val, first, second = hill_derivatives(a, half_sat, shape)
    np.testing.assert_allclose(s_val, hill(a, half_sat, shape))
    fd1 = (hill(a + h, half_sat, shape) - hill(a - h, half_sat, shape)) / (2 * h)
    fd2 = (
        hill(a + h, half_sat, shape)
        - 2 * hill(a, half_sat, shape)
        + hill(a - h, half_sat, shape)
    ) / h**2
    np.testing.assert_allclose(first, fd1, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(second, fd2, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("shape", [1.5, 2.0, 4.0])
def test_second_derivative_vanishes_at_inflection(shape):
    a_dag = inflection_point(2.0, shape)
    assert abs(hill_derivatives(a_dag, 2.0, shape)[2]) < 1e-12
    assert inflection_point(2.0, 1.0) is None


def test_quadratic_approximation_for_small_variation():
    # Proposition price: the second-order term dominates for small amplitude
    alpha, beta, half_sat, shape = 0.5, 30.0, 1.0, 2.0
    x_bar = 1.0 * (1 - alpha)
    burn_in, n = 52 * 5, 52 * 20
    t = np.arange(burn_in + n)
    for amplitude, rtol in [(0.02, 2e-2), (0.1, 5e-2)]:
        x = x_bar * (1 + amplitude * np.cos(2 * np.pi * t / 52))
        # drop the burn-in so that the adstock is stationary and E[delta] = 0
        adstock = geometric_adstock(x, alpha, initial=x_bar / (1 - alpha))[burn_in:]
        a_bar = x_bar / (1 - alpha)
        exact = revenue_change(adstock, beta, half_sat, shape, a_bar)
        approx = quadratic_revenue_change(adstock, beta, half_sat, shape, a_bar)
        assert exact < 0
        assert exact == pytest.approx(approx, rel=rtol)


@pytest.mark.parametrize("alpha", [0.3, 0.6, 0.9])
def test_frontier_constant_is_loss_times_one_point_variance(alpha):
    # For a sinusoid of spend variance V at omega: T Var(g_m) / sigma^2 =
    # Psi_1(omega) / V and loss = beta |S''| V / (2 D(omega)).
    omega, beta, second, v = 0.4, 25.0, -0.8, 0.37
    d = 1 - 2 * alpha * np.cos(omega) + alpha**2
    var_term = one_point_criterion(omega, alpha, mass=v)
    loss = beta * abs(second) * v / (2 * d)
    assert loss * var_term == pytest.approx(
        frontier_constant(omega, alpha, beta, second), rel=1e-12
    )
    with pytest.raises(ValueError):
        frontier_constant(omega, alpha, beta, 0.1)
