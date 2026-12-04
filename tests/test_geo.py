import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import minimize

from mmm_design.geo import (
    allocate_linear,
    allocate_quadratic,
    envelope_bound,
    equal_split_design,
    optimal_region_count,
    precision_gain,
)


def phi(z):
    return z**2 / (1 + z**2)


@given(st.floats(0.05, 40.0), st.integers(1, 60))
def test_region_count_maximises_equal_splits(kappa, n_regions):
    k = optimal_region_count(kappa, n_regions)
    values = [j * phi(kappa / j) for j in range(1, n_regions + 1)]
    assert k * phi(kappa / k) >= max(values) - 1e-12


@pytest.mark.parametrize("kappa", [1.0, 2.0, 5.0])
def test_integer_kappa_reaches_the_bound(kappa):
    tau, v = 0.5, 4.0
    budget = kappa * np.sqrt(v) / tau
    delta = equal_split_design(budget, tau, v, 10)
    assert np.allclose(delta[delta > 0], np.sqrt(v) / tau)
    bound, _ = envelope_bound(budget, tau, np.full(10, v), np.ones(10))
    assert np.isclose(precision_gain(delta, tau, v), bound)
    assert np.isclose(bound, kappa / (2 * tau**2))


def test_small_budget_goes_to_one_region():
    tau, v = 0.2, 1.0
    budget = 0.8 * np.sqrt(v) / tau  # kappa = 0.8
    delta = equal_split_design(budget, tau, v, 5)
    assert (delta > 0).sum() == 1
    _, value, _ = allocate_linear(budget, tau, np.full(5, v), np.ones(5))
    assert np.isclose(value, precision_gain(delta, tau, v), rtol=1e-6)


def test_large_budget_spreads_over_all_regions():
    tau, v, n = 1.0, 1.0, 4
    budget = 7.0  # kappa = 7 > 4 regions
    delta = equal_split_design(budget, tau, v, n)
    assert np.allclose(delta, budget / n)
    bound, _ = envelope_bound(budget, tau, np.full(n, v), np.ones(n))
    assert np.isclose(precision_gain(delta, tau, v), bound)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000))
def test_heterogeneous_design_stays_below_the_bound(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    v = rng.uniform(0.5, 3.0, n)
    cost = rng.uniform(0.5, 2.0, n)
    tau = float(rng.uniform(0.1, 1.0))
    budget = float(rng.uniform(0.5, 10.0))
    delta, value, bound = allocate_linear(budget, tau, v, cost, starts=5, seed=seed)
    assert np.isclose(cost @ delta, budget)
    assert value <= bound * (1 + 1e-6)
    single = max(precision_gain([budget / cost[g]], tau, v[g]) for g in range(n))
    assert value >= single - 1e-9
    if budget >= np.min(cost * np.sqrt(v) / tau):
        # past the knee of the best region the bound is nearly attained
        assert value >= 0.9 * bound


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000))
def test_water_filling_matches_a_generic_optimiser(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    v = rng.uniform(0.5, 3.0, n)
    cost = rng.uniform(0.5, 2.0, n)
    tau = float(rng.uniform(0.1, 1.0))
    budget = float(rng.uniform(0.5, 20.0))
    delta = allocate_quadratic(budget, tau, v, cost)
    assert np.isclose(cost @ delta**2, budget, rtol=1e-6)
    res = minimize(
        lambda u: -np.sum(u / (tau**2 * u + v)),
        np.full(n, budget / cost.sum()),
        bounds=[(0, None)] * n,
        constraints=({"type": "eq", "fun": lambda u: cost @ u - budget},),
        method="SLSQP",
    )
    assert precision_gain(delta, tau, v) >= -res.fun - 1e-6


def test_region_information_is_quadratic_at_small_amplitude():
    import jax.numpy as jnp

    from mmm_design.geo_model import region_information
    from mmm_design.identifiability import nuisance_basis

    n_weeks = 52
    q = jnp.asarray(nuisance_basis(n_weeks, None, True, 1))
    window = jnp.zeros(n_weeks).at[30:38].set(1.0)
    phi = jnp.log(jnp.array([1.0, 2.0, 1.0, 20.0]))
    info = [
        float(region_information(d, 10.0, 1.0, 0.3, phi, window, n_weeks, q, 5.0))
        for d in (0.01, 0.02, 5.0, 10.0)
    ]
    assert np.isclose(info[1] / info[0], 4.0, rtol=1e-3)
    # saturation: doubling a large heavy-up gains less than four times
    assert 1.0 < info[3] / info[2] < 4.0


def test_caps_are_respected_and_the_bound_holds():
    rng = np.random.default_rng(7)
    v = rng.uniform(0.5, 3.0, 8)
    cost = np.ones(8)
    tau, budget = 0.3, 30.0
    upper = np.full(8, 3.0)  # below the knees sqrt(v) / tau
    delta, value, bound = allocate_linear(budget, tau, v, cost, upper=upper, starts=5)
    assert np.all(delta <= upper + 1e-9)
    assert np.isclose(delta.sum(), min(budget, upper.sum()))
    assert value <= bound * (1 + 1e-6)


def test_hierarchical_laplace_learns_from_treated_regions():
    import jax
    import jax.numpy as jnp

    from mmm_design.bayes import Prior
    from mmm_design.geo_model import log_posterior_variances
    from mmm_design.identifiability import nuisance_basis

    n_weeks, n_regions = 40, 4
    q = jnp.asarray(nuisance_basis(n_weeks, None, True, 0))
    prior = Prior.from_moments(0.5, 0.005, (2.0, 0.005), (1.0, 0.005), (20.0, 0.3))
    theta = jnp.concatenate(
        [jnp.log(jnp.array([1.0, 2.0, 1.0, 20.0])), jnp.zeros(n_regions)]
    )
    window = jnp.zeros(n_weeks).at[20:28].set(1.0)
    sizes, sigmas = jnp.ones(n_regions), jnp.full(n_regions, 5.0)
    key = jax.random.PRNGKey(0)

    def level_var(n_treated):
        spend = jnp.full((n_regions, n_weeks), 10.0).at[:n_treated].add(10.0 * window)
        out = log_posterior_variances(
            theta, key, spend, 10.0, sizes, 0.2, q, sigmas, prior
        )
        return float(out[0])

    none, some = level_var(0), level_var(2)
    assert np.isfinite(none) and np.isfinite(some)
    assert some < none
    assert none <= np.log(0.3**2) + 1e-3
