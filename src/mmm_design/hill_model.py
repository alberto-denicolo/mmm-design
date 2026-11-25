"""Exact Fisher information of the one-channel Hill model, in JAX.

Model: y_t = Z_t' gamma + beta * S(A_t(alpha); K, s) + eps_t, with spend before
the window at its mean x_bar. Parameters (beta, K, s, alpha) are unknown; the
nuisance Z is profiled out. The target is the long-run marginal ROAS at the
operating level, g_m = beta S'(x_bar / (1 - alpha)) / (1 - alpha).

Requires the ``jax`` extra.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def hill(a, half_saturation, shape):
    return 1.0 / (1.0 + (half_saturation / a) ** shape)


def adstock(x, alpha, x_bar):
    """Geometric adstock with stationary carry-in x_bar / (1 - alpha)."""

    def step(carry, x_t):
        carry = alpha * carry + x_t
        return carry, carry

    _, path = jax.lax.scan(step, x_bar / (1.0 - alpha), x)
    return path


def marginal_roas(params, x_bar):
    beta, half_sat, shape, alpha = params
    a_bar = x_bar / (1.0 - alpha)
    slope = jax.grad(lambda a: hill(a, half_sat, shape))(a_bar)
    return beta * slope / (1.0 - alpha)


def relative_variance(x, params, x_bar, q, sigma):
    """Cramer-Rao Var(g_m) / g_m^2 for calendar x; q: orthonormal nuisance basis."""

    def mean(p):
        return p[0] * hill(adstock(x, p[3], x_bar), p[1], p[2])

    jac = jax.jacfwd(mean)(params)
    jac = jac - q @ (q.T @ jac)
    grad = jax.grad(marginal_roas)(params, x_bar)
    g = marginal_roas(params, x_bar)
    # With info = R'R / sigma^2 from the QR of the Jacobian, the quadratic form
    # never builds J'J, whose condition number is the square of J's; near-flat
    # calendars would otherwise give negative variances from rounding.
    r = jnp.linalg.qr(jac, mode="r")
    w = jax.scipy.linalg.solve_triangular(r.T, grad, lower=True)
    return sigma**2 * (w @ w) / g**2


def revenue_loss(x, params, x_bar, tail_weeks, revenue):
    """Lost channel revenue per week of the window, as a fraction of ``revenue``.

    Carryover past the window is counted by extending spend at x_bar for
    ``tail_weeks`` more weeks.
    """
    beta, half_sat, shape, alpha = params
    full = jnp.concatenate([x, jnp.full(tail_weeks, x_bar)])
    path = adstock(full, alpha, x_bar)
    s_bar = hill(x_bar / (1.0 - alpha), half_sat, shape)
    lost = beta * jnp.sum(s_bar - hill(path, half_sat, shape))
    return lost / x.shape[0] / revenue


def parameters_from_operating_point(alpha, shape, ratio, x_bar, revenue):
    """(beta, K, s, alpha) such that a_bar / K = ratio and beta S(a_bar) = revenue."""
    a_bar = x_bar / (1.0 - alpha)
    half_sat = a_bar / ratio
    beta = revenue / hill(a_bar, half_sat, shape)
    return jnp.stack([beta, half_sat, shape, alpha], axis=-1)
