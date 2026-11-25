import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from mmm_design.bayes import (
    Prior,
    laplace,
    laplace_summaries,
    natural_params,
    nested_eig,
    prior_var_logit_alpha,
    simulate,
)
from mmm_design.finite import nuisance_matrix
from mmm_design.hill_model import parameters_from_operating_point, relative_variance

PRIOR = Prior.from_moments(0.5, 0.12, (2.0, 0.3), (1.0, 0.35), (20.0, 0.3))
X_BAR = 0.5


def basis(n=104):
    return jnp.asarray(np.linalg.qr(nuisance_matrix(n, True, 2))[0])


def calendar(n=104, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(X_BAR * np.clip(np.exp(0.4 * rng.normal(size=n)), 0.0, 2.0))


def test_prior_density_matches_scipy():
    phi = jnp.array([0.3, np.log(2.2), np.log(0.8), np.log(18.0)])
    alpha = 1 / (1 + np.exp(-0.3))
    expected = (
        stats.beta.logpdf(alpha, PRIOR.alpha_a, PRIOR.alpha_b)
        + np.log(alpha * (1 - alpha))
        + stats.norm.logpdf(np.log(2.2), np.log(2.0), 0.3)
        + stats.norm.logpdf(np.log(0.8), np.log(1.0), 0.35)
        + stats.norm.logpdf(np.log(18.0), np.log(20.0), 0.3)
    )
    assert float(PRIOR.log_density(phi)) == pytest.approx(expected, rel=1e-10)


def test_prior_variance_of_logit_alpha():
    draws = PRIOR.sample_phi(jax.random.PRNGKey(0), 200_000)
    assert float(jnp.var(draws[:, 0])) == pytest.approx(
        float(prior_var_logit_alpha(PRIOR)), rel=2e-2
    )


def test_natural_parameters_match_operating_point_parametrisation():
    phi = jnp.array([0.0, np.log(2.0), np.log(1.0), np.log(20.0)])
    np.testing.assert_allclose(
        natural_params(phi, X_BAR),
        parameters_from_operating_point(0.5, 2.0, 1.0, X_BAR, 20.0),
        rtol=1e-12,
    )


def test_laplace_variance_approaches_cramer_rao_when_data_dominate():
    # With little noise the prior hardly matters, so the Laplace posterior
    # variance of g_m approaches the Cramer-Rao bound of the exact model.
    sigma = 0.3
    q, x = basis(), calendar()
    phi = jnp.array([0.0, np.log(2.0), np.log(1.0), np.log(20.0)])
    log_rel, _ = laplace_summaries(
        phi, jax.random.PRNGKey(1), x, X_BAR, q, sigma, PRIOR
    )
    cr = relative_variance(x, natural_params(phi, X_BAR), X_BAR, q, sigma)
    assert float(jnp.exp(log_rel)) == pytest.approx(float(cr), rel=0.2)


def test_laplace_mode_is_a_stationary_point():
    q, x = basis(), calendar()
    phi = jnp.array([0.2, np.log(1.8), np.log(0.9), np.log(21.0)])
    y = simulate(jax.random.PRNGKey(2), phi, x, X_BAR, q, 5.0)
    mode, h = laplace(phi, y, x, X_BAR, q, 5.0, PRIOR)
    assert np.all(np.linalg.eigvalsh(np.asarray(h)) > 0)

    from mmm_design.bayes import log_likelihood

    def nlp(p):
        return -(log_likelihood(p, y, x, X_BAR, q, 5.0) + PRIOR.log_density(p))

    assert float(jnp.max(jnp.abs(jax.grad(nlp)(mode)))) < 1e-4


def test_plain_nested_monte_carlo_overestimates_information_gain():
    q, x = basis(), calendar()
    key = jax.random.PRNGKey(3)
    k_out, k_keys = jax.random.split(key)
    outer = PRIOR.sample_phi(k_out, 24)
    keys = jax.random.split(k_keys, 24)
    plain = nested_eig(outer, keys, x, X_BAR, q, 5.0, PRIOR, inner=64)
    is_est = nested_eig(
        outer, keys, x, X_BAR, q, 5.0, PRIOR, inner=64, proposal="laplace"
    )
    assert float(jnp.mean(plain)) > float(jnp.mean(is_est))


def test_cramer_rao_relative_variance_grows_as_inverse_squared_amplitude():
    q, d = basis(), calendar() - X_BAR
    params = natural_params(jnp.array([0.0, np.log(2.0), 0.0, np.log(20.0)]), X_BAR)
    scaled = [
        float(a**2 * relative_variance(X_BAR + a * d, params, X_BAR, q, 5.0))
        for a in (1e-2, 1e-3)
    ]
    assert scaled[0] == pytest.approx(scaled[1], rel=2e-2)


def test_student_draws_log_density_matches_scipy():
    from mmm_design.bayes import _student_draws

    loc = jnp.array([0.1, -0.2, 0.3, 1.0])
    a = np.array(
        [[1.0, 0, 0, 0], [0.3, 0.8, 0, 0], [0.1, -0.2, 0.5, 0], [0, 0.1, 0.2, 1.2]]
    )
    draws, log_q = _student_draws(jax.random.PRNGKey(4), loc, jnp.asarray(a), 5, 5.0)
    expected = stats.multivariate_t(loc=np.asarray(loc), shape=a @ a.T, df=5.0).logpdf(
        np.asarray(draws)
    )
    np.testing.assert_allclose(log_q, expected, rtol=1e-10)


def test_laplace_criterion_equals_its_limit_for_constant_spend():
    # Constant spend leaves a constant mean, absorbed by the intercept: the
    # posterior is the prior and the Laplace step lands on the prior mode.
    from mmm_design.bayes import laplace_limit

    q = basis()
    x = jnp.full(104, X_BAR)
    phi = jnp.array([0.4, np.log(2.5), np.log(0.7), np.log(25.0)])
    log_rel, _ = laplace_summaries(phi, jax.random.PRNGKey(5), x, X_BAR, q, 5.0, PRIOR)
    assert float(log_rel) == pytest.approx(float(laplace_limit(PRIOR, X_BAR)), abs=1e-8)


def test_laplace_criterion_matches_summaries_and_finite_differences():
    from mmm_design.bayes import laplace_criterion

    q, x = basis(), calendar()
    phi = jnp.array([0.2, np.log(1.8), np.log(0.9), np.log(21.0)])
    key = jax.random.PRNGKey(6)
    value = laplace_criterion(phi, key, x, X_BAR, q, 5.0, PRIOR)
    expected, _ = laplace_summaries(phi, key, x, X_BAR, q, 5.0, PRIOR)
    assert float(value) == pytest.approx(float(expected), abs=1e-8)

    grad = jax.grad(laplace_criterion, argnums=2)(phi, key, x, X_BAR, q, 5.0, PRIOR)
    direction = jnp.asarray(np.random.default_rng(7).normal(size=x.shape[0]))
    h = 1e-5
    fd = (
        laplace_criterion(phi, key, x + h * direction, X_BAR, q, 5.0, PRIOR)
        - laplace_criterion(phi, key, x - h * direction, X_BAR, q, 5.0, PRIOR)
    ) / (2 * h)
    assert float(grad @ direction) == pytest.approx(float(fd), rel=1e-4)
