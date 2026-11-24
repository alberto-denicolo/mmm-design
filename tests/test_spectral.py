"""Numerical checks behind the status tags of the C-I draft.

Each test names the statement it supports. Passing tests are numerical
evidence, not proofs.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mmm_design.spectral import (
    c_criterion,
    equivalence_ratio,
    roas_gradient,
    sensitivity,
    transfer_derivative,
)
from mmm_design.transforms import geometric_adstock, hill, transfer_function

alphas = st.floats(min_value=0.02, max_value=0.98)
thetas = st.floats(min_value=0.05, max_value=20.0)


@given(alpha=alphas, omega=st.floats(min_value=0.0, max_value=np.pi))
def test_transfer_derivative_matches_finite_difference(alpha, omega):
    h = 1e-6
    fd = (transfer_function(omega, alpha + h) - transfer_function(omega, alpha - h)) / (
        2 * h
    )
    np.testing.assert_allclose(transfer_derivative(omega, alpha), fd, rtol=1e-6)


@given(alpha=alphas, theta=thetas)
def test_target_gradient_is_sensitivity_at_zero(alpha, theta):
    # eq. (c = v(0)) in Section 2
    np.testing.assert_allclose(
        sensitivity(0.0, alpha, theta), roas_gradient(alpha, theta), rtol=1e-12
    )


@given(alpha=alphas, theta=thetas)
@settings(max_examples=50)
def test_slow_variation_bound_is_strict(alpha, theta):
    # Proposition "slow": |c' v(omega)| < |c|^2 on (0, pi]
    c = roas_gradient(alpha, theta)
    omegas = np.linspace(1e-2, np.pi, 500)
    values = np.abs(sensitivity(omegas, alpha, theta) @ c)
    assert np.all(values < c @ c)


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.7, 0.9])
def test_one_point_criterion_tends_to_one_over_mass(alpha):
    # Proposition "slow": Psi(V delta_omega) -> 1/V as omega -> 0
    mass = 2.5
    psi = c_criterion([1e-4], [mass], alpha, theta=1.0)
    assert psi == pytest.approx(1 / mass, rel=1e-3)
    assert psi > 1 / mass


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("theta", [0.1, 1.0, 10.0])
def test_one_point_criterion_increases_with_frequency(alpha, theta):
    # Conjecture "boundary", first half
    omegas = np.linspace(1e-3, np.pi - 1e-3, 2000)
    psi = np.array([c_criterion([w], [1.0], alpha, theta) for w in omegas])
    assert np.all(np.diff(psi) > 0)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("theta", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("omega_min", [2 * np.pi / 52, 2 * np.pi / 13, 1.0])
def test_boundary_design_satisfies_equivalence_theorem(alpha, theta, omega_min):
    # Conjecture "boundary", via the general equivalence theorem
    omegas = np.linspace(omega_min, np.pi, 2000)
    ratio = equivalence_ratio([omega_min], [1.0], omegas, alpha, theta)
    assert ratio.max() <= 1 + 1e-9


def _mean_sales(params, x):
    mu, beta, half_sat, shape, alpha = params
    adstock = geometric_adstock(x, alpha, initial=x[0] / (1 - alpha))
    return mu + beta * hill(adstock, half_sat, shape)


def _jacobian(params, x, h=1e-6):
    cols = []
    for k in range(len(params)):
        up, down = np.array(params, float), np.array(params, float)
        up[k] += h
        down[k] -= h
        cols.append((_mean_sales(up, x) - _mean_sales(down, x)) / (2 * h))
    return np.column_stack(cols)


def test_constant_spend_information_has_rank_one():
    # Proposition "constant"
    params = [1.0, 2.0, 3.0, 1.5, 0.6]
    info = _jacobian(params, np.full(104, 1.2))
    info = info.T @ info
    s = np.linalg.svd(info, compute_uv=False)
    assert np.sum(s > 1e-8 * s[0]) == 1
    schur = info[1:, 1:] - np.outer(info[1:, 0], info[0, 1:]) / info[0, 0]
    assert np.abs(schur).max() < 1e-6 * info[0, 0]


def test_varying_spend_identifies_all_five_parameters():
    params = [1.0, 2.0, 3.0, 1.5, 0.6]
    x = np.abs(np.random.default_rng(0).normal(size=104)) + 0.5
    info = _jacobian(params, x)
    assert np.linalg.matrix_rank(info.T @ info) == 5


def _reduced_det(z):
    sig = 1 / (1 + np.exp(-z))
    dsig = sig * (1 - sig)
    return np.linalg.det(np.column_stack([np.ones_like(z), sig, dsig, z * dsig]))


def test_hill_determinant_has_constant_sign_on_ordered_points():
    # Conjecture "hill", reduced form {1, sigma, sigma', z sigma'}
    rng = np.random.default_rng(1)
    signs = set()
    for _ in range(5000):
        z = np.sort(rng.uniform(-6, 6, 4))
        if np.min(np.diff(z)) < 0.3:
            continue
        signs.add(np.sign(_reduced_det(z)))
    assert signs == {1.0}


@given(
    half_sat=st.floats(min_value=0.2, max_value=5.0),
    shape=st.floats(min_value=0.3, max_value=5.0),
)
@settings(max_examples=50)
def test_hill_determinant_reduces_to_parameter_free_form(half_sat, shape):
    # Change of variables z = s (log a - log K) in the proof strategy
    a = np.array([0.3, 0.9, 2.0, 4.5]) * half_sat
    s_val = hill(a, half_sat, shape)
    ratio = (a / half_sat) ** shape
    d_k = -shape / half_sat * ratio / (1 + ratio) ** 2
    d_s = np.log(a / half_sat) * ratio / (1 + ratio) ** 2
    full = np.linalg.det(np.column_stack([np.ones(4), s_val, d_k, d_s]))
    z = shape * np.log(a / half_sat)
    expected = (-shape / half_sat) * (1 / shape) * _reduced_det(z)
    np.testing.assert_allclose(full, expected, rtol=1e-6, atol=1e-14)
