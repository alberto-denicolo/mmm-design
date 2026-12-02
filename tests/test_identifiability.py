import jax.numpy as jnp
import numpy as np

from mmm_design.hill_model import relative_variance
from mmm_design.identifiability import (
    channel_parameters,
    nuisance_basis,
    relative_variances,
)


def spend(n_ch, n_weeks, seed):
    rng = np.random.default_rng(seed)
    x = 1 + 0.6 * rng.normal(size=(n_ch, n_weeks))
    return jnp.asarray(np.clip(x, 0, 3) / np.clip(x, 0, 3).mean(axis=1, keepdims=True))


def test_one_channel_matches_hill_model():
    x = spend(1, 80, 0)
    q = jnp.asarray(nuisance_basis(80))
    params = channel_parameters([0.4], [2.0], [0.8])
    ours = relative_variances(x, params, jnp.ones(1), q)[0]
    reference = relative_variance(x[0], params[0], 1.0, q, 1.0)
    assert np.isclose(ours, reference, rtol=1e-8)


def test_free_of_other_effect_sizes_and_scales_with_own():
    x = spend(3, 100, 1)
    q = jnp.asarray(nuisance_basis(100))
    params = channel_parameters([0.3, 0.5, 0.7], [1.5, 2.0, 2.5], [0.7, 1.0, 1.4])
    base = relative_variances(x, params, jnp.ones(3), q)
    scaled = params.at[1, 0].multiply(5.0).at[2, 0].multiply(0.2)
    other = relative_variances(x, scaled, jnp.ones(3), q)
    assert np.isclose(other[0], base[0], rtol=1e-8)
    assert np.isclose(other[1], base[1] / 25.0, rtol=1e-8)
    assert np.isclose(other[2], base[2] * 25.0, rtol=1e-8)


def test_controls_never_reduce_the_bound():
    x = spend(2, 90, 2)
    params = channel_parameters([0.5, 0.5], [2.0, 2.0], [1.0, 1.0])
    controls = np.random.default_rng(3).normal(size=(90, 3))
    without = relative_variances(
        x, params, jnp.ones(2), jnp.asarray(nuisance_basis(90))
    )
    with_c = relative_variances(
        x, params, jnp.ones(2), jnp.asarray(nuisance_basis(90, controls))
    )
    assert np.all(with_c >= without * (1 - 1e-10))


def test_nuisance_basis_drops_constant_and_collinear_controls():
    controls = np.column_stack([np.ones(60), np.arange(60.0), np.arange(60.0) * 2])
    q = nuisance_basis(60, controls, n_fourier=1)
    assert q.shape[1] == 4  # intercept, trend, one Fourier pair
    assert np.allclose(q.T @ q, np.eye(4))
