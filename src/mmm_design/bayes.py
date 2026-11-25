"""Posterior-based design criteria for the one-channel Hill model, in JAX.

Parameters are written in unconstrained coordinates
phi = (logit alpha, log s, log r, log c), where r = a_bar / K is the operating
point and c = beta S(a_bar) the weekly contribution of the channel; the prior
is a product of a Beta on alpha and log-normals on s, r and c. The nuisance
terms (intercept, trend, Fourier) have a flat prior and are integrated out,
which leaves the likelihood of the residuals orthogonal to them.

Requires the ``jax`` extra.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import betaln, logsumexp

from mmm_design.hill_model import adstock, hill, marginal_roas

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class Prior:
    """Beta(a, b) on alpha; log-normal on s, r, c with medians and log-sds."""

    alpha_a: float
    alpha_b: float
    shape_median: float
    shape_log_sd: float
    ratio_median: float
    ratio_log_sd: float
    contribution_median: float
    contribution_log_sd: float

    @classmethod
    def from_moments(cls, alpha_mean, alpha_sd, shape, ratio, contribution):
        """``shape``, ``ratio``, ``contribution`` are (median, log_sd) pairs."""
        k = alpha_mean * (1 - alpha_mean) / alpha_sd**2 - 1
        return cls(alpha_mean * k, (1 - alpha_mean) * k, *shape, *ratio, *contribution)

    def sample_phi(self, key, n):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        alpha = jax.random.beta(k1, self.alpha_a, self.alpha_b, (n,))
        alpha = jnp.clip(alpha, 1e-4, 1 - 1e-4)
        z = jax.random.normal(k2, (n, 3)) * jnp.array(
            [self.shape_log_sd, self.ratio_log_sd, self.contribution_log_sd]
        )
        logs = jnp.log(
            jnp.array([self.shape_median, self.ratio_median, self.contribution_median])
        )
        return jnp.column_stack([jnp.log(alpha / (1 - alpha)), logs + z])

    def log_density(self, phi):
        """Log prior density of phi (unconstrained coordinates, Jacobian included)."""
        logit_a = phi[0]
        log_a = -jax.nn.softplus(-logit_a)
        log_1ma = -jax.nn.softplus(logit_a)
        # Beta density times the Jacobian alpha (1 - alpha) of the logit map
        lp = (
            self.alpha_a * log_a
            + self.alpha_b * log_1ma
            - betaln(self.alpha_a, self.alpha_b)
        )
        mu = jnp.log(
            jnp.array([self.shape_median, self.ratio_median, self.contribution_median])
        )
        sd = jnp.array([self.shape_log_sd, self.ratio_log_sd, self.contribution_log_sd])
        lp += jnp.sum(
            -0.5 * ((phi[1:] - mu) / sd) ** 2 - jnp.log(sd) - 0.5 * jnp.log(2 * jnp.pi)
        )
        return lp


def natural_params(phi, x_bar):
    """(beta, K, s, alpha) from unconstrained phi."""
    alpha = jax.nn.sigmoid(phi[0])
    shape, ratio, contribution = jnp.exp(phi[1]), jnp.exp(phi[2]), jnp.exp(phi[3])
    a_bar = x_bar / (1 - alpha)
    half_sat = a_bar / ratio
    beta = contribution / hill(a_bar, half_sat, shape)
    return jnp.stack([beta, half_sat, shape, alpha])


def mean_path(phi, x, x_bar):
    beta, half_sat, shape, alpha = natural_params(phi, x_bar)
    return beta * hill(adstock(x, alpha, x_bar), half_sat, shape)


def target(phi, x_bar):
    return marginal_roas(natural_params(phi, x_bar), x_bar)


def log_likelihood(phi, y_resid, x, x_bar, q, sigma):
    """Gaussian log-likelihood of nuisance-free residuals, up to a constant."""
    m = mean_path(phi, x, x_bar)
    r = y_resid - (m - q @ (q.T @ m))
    return -0.5 * jnp.sum(r**2) / sigma**2


def simulate(key, phi, x, x_bar, q, sigma):
    """Residual data: the projection of mean + noise off the nuisance space."""
    m = mean_path(phi, x, x_bar)
    y = m + sigma * jax.random.normal(key, m.shape)
    return y - q @ (q.T @ y)


def laplace(phi0, y_resid, x, x_bar, q, sigma, prior, steps=40):
    """MAP by damped Newton from phi0, and the Hessian of the negative log posterior.

    The returned Hessian has its eigenvalues floored, so it is always a valid
    precision even if the search stopped short of a strict local minimum.
    """

    def neg_log_post(phi):
        return -(
            log_likelihood(phi, y_resid, x, x_bar, q, sigma) + prior.log_density(phi)
        )

    grad = jax.grad(neg_log_post)
    hess = jax.hessian(neg_log_post)

    fractions = jnp.append(0.5 ** jnp.arange(12), 0.0)

    def step(phi, _):
        g, h = grad(phi), hess(phi)
        # Levenberg-style damping keeps the step a descent direction; the
        # backtracking grid then picks the best fraction, or stays put
        eig = jnp.linalg.eigvalsh(h)
        lam = jnp.maximum(0.0, -1.5 * eig[0]) + 1e-8 * eig[-1]
        delta = jnp.linalg.solve(h + lam * jnp.eye(4), g)
        trials = phi - fractions[:, None] * delta
        values = jax.vmap(neg_log_post)(trials)
        values = jnp.where(jnp.isfinite(values), values, jnp.inf)
        return trials[jnp.argmin(values)], None

    phi_map, _ = jax.lax.scan(step, phi0, None, length=steps)
    return phi_map, _floor_eigenvalues(hess(phi_map))


def _floor_eigenvalues(h):
    eig, vec = jnp.linalg.eigh(0.5 * (h + h.T))
    eig = jnp.maximum(eig, 1e-6 * eig[-1])
    return (vec * eig) @ vec.T


def laplace_summaries(phi_true, key, x, x_bar, q, sigma, prior):
    """Per outer draw: log relative posterior variance of g_m, log Var(logit alpha)."""
    y = simulate(key, phi_true, x, x_bar, q, sigma)
    phi_map, h = laplace(phi_true, y, x, x_bar, q, sigma, prior)
    cov = jnp.linalg.inv(h)
    g = target(phi_map, x_bar)
    dg = jax.grad(target)(phi_map, x_bar)
    log_rel_var = jnp.log(dg @ cov @ dg / g**2)
    log_var_alpha = jnp.log(cov[0, 0])
    return log_rel_var, log_var_alpha


def laplace_criterion(phi_true, key, x, x_bar, q, sigma, prior):
    """Log relative posterior variance of g_m, differentiable in the calendar.

    The mode is found without gradients and then moved by one Newton step
    computed with gradients. At a stationary point that step is zero in value,
    and its derivative with respect to x is the implicit-function derivative
    -H^{-1} d(grad)/dx of the mode, so the result has the right gradient
    without differentiating through the Newton iterations.
    """
    y = simulate(key, phi_true, x, x_bar, q, sigma)
    mode, _ = laplace(
        phi_true,
        jax.lax.stop_gradient(y),
        jax.lax.stop_gradient(x),
        x_bar,
        q,
        sigma,
        prior,
    )
    mode = jax.lax.stop_gradient(mode)

    def neg_log_post(phi):
        return -(log_likelihood(phi, y, x, x_bar, q, sigma) + prior.log_density(phi))

    h = _floor_eigenvalues(jax.hessian(neg_log_post)(mode))
    phi = mode - jnp.linalg.solve(h, jax.grad(neg_log_post)(mode))
    h = _floor_eigenvalues(jax.hessian(neg_log_post)(phi))
    g = target(phi, x_bar)
    dg = jax.grad(target)(phi, x_bar)
    return jnp.log(dg @ jnp.linalg.solve(h, dg) / g**2)


def prior_mode(prior):
    """Mode of the prior in phi; unique, since -log density is strictly convex."""
    return jnp.log(
        jnp.array(
            [
                prior.alpha_a / prior.alpha_b,
                prior.shape_median,
                prior.ratio_median,
                prior.contribution_median,
            ]
        )
    )


def laplace_limit(prior, x_bar):
    """Log relative variance of g_m from the Laplace approximation of the prior.

    This is the value of the Laplace criterion when the data carry no
    information, the limit for calendars of vanishing amplitude.
    """
    mode = prior_mode(prior)
    h = jax.hessian(lambda p: -prior.log_density(p))(mode)
    g = target(mode, x_bar)
    dg = jax.grad(target)(mode, x_bar)
    return jnp.log(dg @ jnp.linalg.solve(h, dg) / g**2)


def prior_var_logit_alpha(prior):
    """Variance of logit(alpha) under Beta(a, b): trigamma(a) + trigamma(b)."""
    return jax.scipy.special.polygamma(1, prior.alpha_a) + jax.scipy.special.polygamma(
        1, prior.alpha_b
    )


def _student_draws(key, loc, chol, n, df):
    """Draws from a multivariate t (scale chol chol') and their log density."""
    d = loc.shape[0]
    k_z, k_g = jax.random.split(key)
    z = jax.random.normal(k_z, (n, d))
    u = 2.0 * jax.random.gamma(k_g, df / 2.0, (n,))  # chi-squared, df degrees
    draws = loc + (z * jnp.sqrt(df / u)[:, None]) @ chol.T
    m = jnp.sum(z**2, axis=1) * df / u  # squared Mahalanobis distance
    log_q = (
        jax.scipy.special.gammaln((df + d) / 2)
        - jax.scipy.special.gammaln(df / 2)
        - 0.5 * d * jnp.log(df * jnp.pi)
        - jnp.sum(jnp.log(jnp.diag(chol)))
        - 0.5 * (df + d) * jnp.log1p(m / df)
    )
    return draws, log_q


def nested_eig(
    phi_outer,
    keys,
    x,
    x_bar,
    q,
    sigma,
    prior,
    inner,
    proposal="prior",
    df=5.0,
    batch_size=16,
):
    """Nested Monte Carlo estimate of the expected information gain about phi.

    For each outer draw, log p(y) is estimated with ``inner`` draws either from
    the prior (plain nested Monte Carlo) or from a multivariate t with ``df``
    degrees of freedom centred at the Laplace mode, with the Laplace covariance
    as scale, used as importance proposal; its tails are heavier than the
    posterior's in this model (Gaussian noise, log-normal and logit-Beta
    priors), so the importance weights have finite variance.
    Returns the per-draw estimates of log p(y | phi) - log p(y). Outer draws
    are processed ``batch_size`` at a time, which bounds memory for large
    ``inner``.
    """

    def one(phi_true, key):
        k_y, k_in = jax.random.split(key)
        y = simulate(k_y, phi_true, x, x_bar, q, sigma)
        ll_true = log_likelihood(phi_true, y, x, x_bar, q, sigma)
        if proposal == "prior":
            phis = prior.sample_phi(k_in, inner)
            lw = jax.vmap(lambda p: log_likelihood(p, y, x, x_bar, q, sigma))(phis)
        else:
            mode, h = laplace(phi_true, y, x, x_bar, q, sigma, prior)
            chol = jnp.linalg.cholesky(jnp.linalg.inv(h))
            phis, log_q = _student_draws(k_in, mode, chol, inner, df)
            lw = (
                jax.vmap(
                    lambda p: (
                        log_likelihood(p, y, x, x_bar, q, sigma) + prior.log_density(p)
                    )
                )(phis)
                - log_q
            )
        # Draws far in the tails can overflow the Hill curve; their prior
        # density is negligible, so they get zero weight instead of NaN.
        lw = jnp.where(jnp.isfinite(lw), lw, -jnp.inf)
        log_marginal = logsumexp(lw) - jnp.log(inner)
        return ll_true - log_marginal

    return jax.lax.map(lambda a: one(*a), (phi_outer, keys), batch_size=batch_size)
