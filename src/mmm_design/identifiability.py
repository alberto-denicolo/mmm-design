"""Cramer-Rao bounds for several channels in the Hill model, and the
identifiability index of a spend history.

Model: y_t = Z_t' gamma + sum_c beta_c S(A_t(alpha_c; x_c); K_c, s_c) + eps_t,
each channel with spend before the window at its mean. The relative variance
Var(g_c) / g_c^2 of the long-run marginal ROAS of channel c equals
(sigma / beta_c)^2 times a function of the spend, the nuisance and the
(K, s, alpha) of all channels; it does not depend on any other beta. Ratios of
relative variances of the same channel under two calendars are therefore free
of effect sizes and noise, and are computed here with beta = sigma = 1.

Requires the ``jax`` extra.
"""

import jax
import jax.numpy as jnp
import numpy as np

from mmm_design.hill_model import (
    adstock,
    hill,
    marginal_roas,
    parameters_from_operating_point,
)

jax.config.update("jax_enable_x64", True)


def channel_parameters(alpha, shape, ratio, x_bar=1.0):
    """(C, 4) parameters (beta, K, s, alpha) with beta S(a_bar) = 1 per channel."""
    return parameters_from_operating_point(
        jnp.asarray(alpha), jnp.asarray(shape), jnp.asarray(ratio), x_bar, 1.0
    )


def mean_sales(spend, params, x_bar):
    """Sum over channels of beta_c S(A_c); spend (C, T), params (C, 4), x_bar (C,)."""

    def one(x, p, xb):
        return p[0] * hill(adstock(x, p[3], xb), p[1], p[2])

    return jax.vmap(one)(spend, params, x_bar).sum(axis=0)


def relative_variances(spend, params, x_bar, q):
    """Cramer-Rao Var(g_c) / g_c^2 for every channel, with beta = sigma = 1 scaling.

    ``q`` is an orthonormal basis of the nuisance regressors. Parameters enter
    as log beta and (K, s, alpha), so the gradient of log g_c is free of beta.
    """
    n_ch = params.shape[0]

    def mean(theta):
        p = theta.reshape(n_ch, 4)
        p = p.at[:, 0].set(jnp.exp(p[:, 0]))
        return mean_sales(spend, p, x_bar)

    theta = params.at[:, 0].set(jnp.log(params[:, 0])).reshape(-1)
    jac = jax.jacfwd(mean)(theta)
    jac = jac - q @ (q.T @ jac)
    r = jnp.linalg.qr(jac, mode="r")

    def log_roas(theta, c):
        p = theta.reshape(n_ch, 4)[c]
        p = p.at[0].set(jnp.exp(p[0]))
        return jnp.log(marginal_roas(p, x_bar[c]))

    out = []
    for c in range(n_ch):
        grad = jax.grad(log_roas)(theta, c)
        w = jax.scipy.linalg.solve_triangular(r.T, grad, lower=True)
        out.append(w @ w)
    return jnp.stack(out)


def nuisance_basis(n_weeks, controls=None, trend=True, n_fourier=2, period=52.0):
    """Orthonormal basis of intercept, trend, Fourier pairs and extra controls."""
    t = np.arange(n_weeks, dtype=float)
    cols = [np.ones(n_weeks)]
    if trend:
        cols.append(t / n_weeks)
    for k in range(1, n_fourier + 1):
        cols += [np.sin(2 * np.pi * k * t / period), np.cos(2 * np.pi * k * t / period)]
    if controls is not None:
        controls = np.atleast_2d(np.asarray(controls, dtype=float))
        if controls.shape[0] != n_weeks:
            controls = controls.T
        sd = controls.std(axis=0)
        controls = (controls - controls.mean(axis=0))[:, sd > 0] / sd[sd > 0]
        cols += list(controls.T)
    z = np.column_stack(cols)
    q, r = np.linalg.qr(z)
    keep = np.abs(np.diag(r)) > 1e-8 * np.abs(r).max()
    return q[:, keep]
