"""Hierarchical one-channel Hill model over regions, and its Laplace posterior.

Region g has spend x_g with mean x_bar_g = size_g * x_bar and weekly channel
contribution c_g = size_g * c * exp(tau * z_g), z_g ~ N(0, 1), so that region
effects are partially pooled on the log scale with known tau. Carryover,
shape and operating point are shared. Parameters are
theta = (phi, z), with phi = (logit alpha, log s, log r, log c) as in
``mmm_design.bayes``. The target is the log long-run marginal ROAS of a
region with z = 0, which does not depend on its size. Every region has its own
nuisance terms (flat prior, integrated out).

Requires the ``jax`` extra.
"""

import jax
import jax.numpy as jnp

from mmm_design.bayes import natural_params, target
from mmm_design.hill_model import adstock, hill

jax.config.update("jax_enable_x64", True)


def region_means(theta, spend, x_bar, sizes, tau):
    """Mean channel contribution of every region, shape (G, T)."""
    phi, z = theta[:4], theta[4:]

    def one(x, size, zg):
        offset = jnp.array([0.0, 0.0, 0.0, jnp.log(size) + tau * zg])
        beta, half_sat, shape, alpha = natural_params(phi + offset, size * x_bar)
        return beta * hill(adstock(x, alpha, size * x_bar), half_sat, shape)

    return jax.vmap(one)(spend, sizes, z)


def neg_log_posterior(theta, y_resid, spend, x_bar, sizes, tau, q, sigmas, prior):
    m = region_means(theta, spend, x_bar, sizes, tau)
    r = y_resid - (m - (m @ q) @ q.T)
    loglik = -0.5 * jnp.sum((r / sigmas[:, None]) ** 2)
    z = theta[4:]
    return -(loglik + prior.log_density(theta[:4]) - 0.5 * jnp.sum(z**2))


def simulate(key, theta, spend, x_bar, sizes, tau, q, sigmas):
    """Residual data of every region, off its nuisance space."""
    m = region_means(theta, spend, x_bar, sizes, tau)
    y = m + sigmas[:, None] * jax.random.normal(key, m.shape)
    return y - (y @ q) @ q.T


def laplace(theta0, y_resid, spend, x_bar, sizes, tau, q, sigmas, prior, steps=30):
    """Posterior mode by damped Newton from theta0, and the Hessian there."""

    def f(theta):
        return neg_log_posterior(
            theta, y_resid, spend, x_bar, sizes, tau, q, sigmas, prior
        )

    grad, hess = jax.grad(f), jax.hessian(f)
    fractions = jnp.append(0.5 ** jnp.arange(12), 0.0)
    eye = jnp.eye(theta0.shape[0])

    def step(theta, _):
        g, h = grad(theta), hess(theta)
        eig = jnp.linalg.eigvalsh(h)
        lam = jnp.maximum(0.0, -1.5 * eig[0]) + 1e-8 * eig[-1]
        trials = theta - fractions[:, None] * jnp.linalg.solve(h + lam * eye, g)
        values = jax.vmap(f)(trials)
        values = jnp.where(jnp.isfinite(values), values, jnp.inf)
        return trials[jnp.argmin(values)], None

    theta_map, _ = jax.lax.scan(step, theta0, None, length=steps)
    h = hess(theta_map)
    eig, vec = jnp.linalg.eigh(0.5 * (h + h.T))
    eig = jnp.maximum(eig, 1e-6 * eig[-1])
    return theta_map, (vec * eig) @ vec.T


def log_posterior_variances(theta, key, spend, x_bar, sizes, tau, q, sigmas, prior):
    """Laplace log posterior variances for one simulated data set.

    Returns those of the log contribution of a typical region (log c, the
    effect level that the conjugate theory is about) and of its log long-run
    marginal ROAS (which also depends on the shared carryover and shape).
    """
    y = simulate(key, theta, spend, x_bar, sizes, tau, q, sigmas)
    theta_map, h = laplace(theta, y, spend, x_bar, sizes, tau, q, sigmas, prior)
    cov = jnp.linalg.inv(h)

    def log_target(t):
        return jnp.log(target(t[:4], x_bar))

    grad = jax.grad(log_target)(theta_map)
    return jnp.stack([jnp.log(cov[3, 3]), jnp.log(grad @ cov @ grad)])


def region_information(delta, x_bar, size, tau, phi, window, n_weeks, q, sigma):
    """Fisher information about z_g from one region with amplitude delta.

    The other parameters are held at phi. Divided by tau^2 this is the
    information about the region's log effect, whose inverse is v / delta^2
    in the conjugate model.
    """
    spend = jnp.full(n_weeks, size * x_bar) + delta * window

    def mean(zg):
        theta = jnp.concatenate([phi, jnp.array([zg])])
        return region_means(theta, spend[None, :], x_bar, jnp.array([size]), tau)[0]

    d = jax.jacfwd(mean)(0.0)
    d = d - q @ (q.T @ d)
    return d @ d / sigma**2
