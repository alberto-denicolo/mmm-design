import jax.numpy as jnp
import numpy as np
import pytest

from mmm_design.finite import nuisance_matrix, roas_variance_finite
from mmm_design.hill_model import (
    adstock,
    marginal_roas,
    parameters_from_operating_point,
    relative_variance,
    revenue_loss,
)
from mmm_design.price import hill_derivatives
from mmm_design.transforms import geometric_adstock


def test_adstock_matches_numpy_reference():
    rng = np.random.default_rng(0)
    x = rng.gamma(2.0, size=60)
    np.testing.assert_allclose(
        adstock(jnp.asarray(x), 0.6, 1.3),
        geometric_adstock(x, 0.6, initial=1.3 / 0.4),
        rtol=1e-12,
    )


def test_operating_point_parametrisation():
    p = parameters_from_operating_point(0.5, 2.0, 1.0, 0.5, 20.0)
    beta, half_sat, shape, alpha = (float(v) for v in p)
    assert half_sat == pytest.approx(1.0)
    s_val, s1, _ = hill_derivatives(1.0, half_sat, shape)
    assert beta * s_val == pytest.approx(20.0)
    assert float(marginal_roas(p, 0.5)) == pytest.approx(beta * s1 / 0.5)


def test_constant_calendar_costs_nothing():
    p = parameters_from_operating_point(0.5, 2.0, 1.0, 0.5, 20.0)
    assert float(revenue_loss(jnp.full(52, 0.5), p, 0.5, 40, 20.0)) == pytest.approx(
        0.0, abs=1e-12
    )


def test_exact_variance_with_known_shape_reduces_to_linear_theory():
    # With K and s held fixed (only beta and alpha free) and tiny amplitude, the
    # exact Hill information is that of the linear model with theta = beta S'.
    n = 104
    z = nuisance_matrix(n, trend=True, n_fourier=2)
    q = jnp.asarray(np.linalg.qr(z)[0])
    x_bar, alpha = 0.5, 0.5
    p = parameters_from_operating_point(alpha, 2.0, 1.0, x_bar, 20.0)
    t = np.arange(n)
    u = 1e-3 * x_bar * np.cos(2 * np.pi * t / 93)
    x = jnp.asarray(x_bar + u)

    import jax

    def mean(theta2):
        full = p.at[0].set(theta2[0]).at[3].set(theta2[1])
        from mmm_design.hill_model import adstock as ad
        from mmm_design.hill_model import hill

        return full[0] * hill(ad(x, full[3], x_bar), full[1], full[2])

    jac = jax.jacfwd(mean)(jnp.array([p[0], p[3]]))
    jac = jac - q @ (q.T @ jac)
    info = np.asarray(jac.T @ jac)
    _, s1, _ = hill_derivatives(1.0, float(p[1]), 2.0)
    beta = float(p[0])
    # gradient of g_m in (beta, alpha) at fixed K, s: includes the move of a_bar
    g = beta * s1 / (1 - alpha)
    grad = np.asarray(
        jax.grad(
            lambda b_a: marginal_roas(p.at[0].set(b_a[0]).at[3].set(b_a[1]), x_bar)
        )(jnp.array([p[0], p[3]]))
    )
    exact = grad @ np.linalg.solve(info, grad) / g**2
    linear = roas_variance_finite(u, alpha, beta * s1, z) / g**2
    # the two parametrisations differ by the shift of a_bar with alpha, a
    # second-order effect at this amplitude
    assert exact == pytest.approx(linear, rel=5e-2)


def test_unknown_shape_costs_precision():
    n = 104
    q = jnp.asarray(np.linalg.qr(nuisance_matrix(n, True, 2))[0])
    p = parameters_from_operating_point(0.5, 2.0, 1.0, 0.5, 20.0)
    rng = np.random.default_rng(1)
    x = jnp.asarray(0.5 * np.exp(0.3 * rng.normal(size=n)))
    rv = float(relative_variance(x, p, 0.5, q, 5.0))
    assert np.isfinite(rv) and rv > 0
