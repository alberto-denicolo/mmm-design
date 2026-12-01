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


def test_unknown_hill_shape_inflates_roas_variance_by_closed_form():
    # Sinusoidal spend with periodic (infinite-past) adstock, intercept only,
    # (beta, K, s, alpha) unknown at the half-saturation point: relative to the
    # linear model with (theta, alpha) unknown, the Cramer-Rao variance of the
    # long-run marginal ROAS is inflated by 1 + 9 (1 - alpha)^2 cos^2(w/2) / D(w)
    # as the amplitude vanishes. a = 0.05 is close enough to the limit; much
    # smaller amplitudes make the information matrix ill-conditioned.
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    jax.config.update("jax_enable_x64", True)
    from mmm_design.hill_model import hill as hill_jax

    alpha, shape, half_sat, n, amp = 0.5, 2.0, 1.0, 104, 0.05
    w = 2 * np.pi / n
    t = jnp.arange(n)
    x_bar = half_sat * (1 - alpha)

    def adstock_periodic(al):
        gain = 1 / (1 - al * jnp.exp(-1j * w))
        return x_bar / (1 - al) + x_bar * amp * jnp.real(gain * jnp.exp(1j * w * t))

    def roas_variance(mean, params, target):
        jac = jax.jacfwd(mean)(params)
        jac = jac - jac.mean(axis=0)  # intercept profiled out
        grad = jax.grad(target)(params)
        return float(grad @ jnp.linalg.solve(jac.T @ jac, grad))

    beta = 20.0 / hill_jax(half_sat, half_sat, shape)
    params = jnp.array([beta, half_sat, shape, alpha])

    def roas_hill(p):
        slope = jax.grad(lambda a: hill_jax(a, p[1], p[2]))(x_bar / (1 - p[3]))
        return p[0] * slope / (1 - p[3])

    v_hill = roas_variance(
        lambda p: p[0] * hill_jax(adstock_periodic(p[3]), p[1], p[2]),
        params,
        roas_hill,
    )
    theta = float(roas_hill(params)) * (1 - alpha)
    v_linear = roas_variance(
        lambda p: p[0] * adstock_periodic(p[1]),
        jnp.array([theta, alpha]),
        lambda p: p[0] / (1 - p[1]),
    )
    d = 1 - 2 * alpha * np.cos(w) + alpha**2
    expected = 1 + 9 * (1 - alpha) ** 2 * np.cos(w / 2) ** 2 / d
    assert v_hill / v_linear == pytest.approx(expected, rel=0.01)
