"""Numerical checks behind the status tags of the paper draft.

Each test names the statement it supports. Passing tests are numerical
evidence, not proofs.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mmm_design.spectral import (
    c_criterion,
    design_information,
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


# Checks added with the drafted proofs (Lemma rank, Theorems one-point,
# boundary, spectral (ii), Lemma inflection).

from mmm_design.spectral import information_at, one_point_criterion  # noqa: E402


@given(alpha=alphas, theta=thetas, omega=st.floats(min_value=0.01, max_value=3.1))
def test_information_determinant_formula(alpha, theta, omega):
    d = 1 - 2 * alpha * np.cos(omega) + alpha**2
    expected = theta**2 * np.sin(omega) ** 2 / d**4
    np.testing.assert_allclose(
        np.linalg.det(information_at(omega, alpha, theta)), expected, rtol=1e-7
    )


@given(alpha=alphas, theta=thetas, omega=st.floats(min_value=0.01, max_value=3.0))
def test_one_point_closed_form(alpha, theta, omega):
    direct = c_criterion([omega], [1.7], alpha, theta)
    np.testing.assert_allclose(
        direct, one_point_criterion(omega, alpha, mass=1.7), rtol=1e-7
    )


@given(alpha=alphas, theta=thetas, omega0=st.floats(min_value=0.02, max_value=3.0))
def test_boundary_dual_vector(alpha, theta, omega0):
    # M(omega0) u_bar = lambda c with u_bar = (1, (1 + alpha) / theta)
    u_bar = np.array([1.0, (1 + alpha) / theta])
    d = 1 - 2 * alpha * np.cos(omega0) + alpha**2
    lam = (1 - alpha) ** 2 * (1 + np.cos(omega0)) / d**2
    np.testing.assert_allclose(
        information_at(omega0, alpha, theta) @ u_bar,
        lam * roas_gradient(alpha, theta),
        rtol=1e-9,
    )


@given(
    alpha=alphas,
    theta=thetas,
    omega0=st.floats(min_value=0.05, max_value=2.5),
    data=st.data(),
)
@settings(max_examples=200)
def test_no_design_beats_the_boundary(alpha, theta, omega0, data):
    k = data.draw(st.integers(min_value=1, max_value=5))
    freqs = data.draw(
        st.lists(st.floats(min_value=omega0, max_value=3.1), min_size=k, max_size=k)
    )
    raw = data.draw(
        st.lists(st.floats(min_value=0.01, max_value=1.0), min_size=k, max_size=k)
    )
    weights = np.array(raw) / np.sum(raw)
    best = one_point_criterion(omega0, alpha)
    try:
        value = c_criterion(freqs, weights, alpha, theta)
    except np.linalg.LinAlgError:
        return
    assert value >= best * (1 - 1e-9)


def test_finite_sample_correction_matches_leading_term():
    # Theorem spectral (ii) for AR(1) spend: exact E[I_T / T] - Gamma versus
    # -(2 pi f_x(0) / T) c c'; the difference must be O(1 / T^2).
    alpha, theta, phi = 0.6, 1.5, 0.5
    w = np.linspace(-np.pi, np.pi, 40001)
    dw = w[1] - w[0]
    f = 1 / (2 * np.pi) / np.abs(1 - phi * np.exp(-1j * w)) ** 2
    v = sensitivity(w, alpha, theta).T

    def gamma(h):
        weights = np.exp(1j * h * w) * f * dw
        return np.real(np.einsum("iw,jw,w->ij", v, v.conj(), weights))

    c = roas_gradient(alpha, theta)
    f0 = 1 / (2 * np.pi) / (1 - phi) ** 2
    rel = []
    for n in (104, 260):
        lags = range(-n + 1, n)
        var_bar = sum((1 - abs(h) / n) * gamma(h) for h in lags) / n
        lead = (2 * np.pi * f0 / n) * np.outer(c, c)
        rel.append(np.abs(var_bar - lead).max() / np.abs(lead).max())
    # relative error of the leading term is O(1/T): small, and shrinking
    # by about 104/260 between the two sample sizes
    assert rel[0] < 0.1
    assert rel[1] < 0.5 * rel[0]


@pytest.mark.parametrize("shape", [0.7, 1.0, 1.5, 3.0])
def test_hill_second_derivative_sign_changes_at_inflection(shape):
    half_sat = 2.0
    a = np.linspace(0.05, 10, 20001)
    s_val = hill(a, half_sat, shape)
    second = np.gradient(np.gradient(s_val, a), a)[5:-5]
    a = a[5:-5]
    if shape <= 1:
        assert np.all(second < 1e-9)
    else:
        a_dagger = half_sat * ((shape - 1) / (shape + 1)) ** (1 / shape)
        assert np.all(second[a < 0.95 * a_dagger] > 0)
        assert np.all(second[a > 1.05 * a_dagger] < 0)


@pytest.mark.parametrize("alpha", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_carryover_target_interior_optimum(alpha):
    # Proposition alpha-target: closed form and location of the optimum
    theta = 1.3
    omegas = np.linspace(1e-3, np.pi - 1e-3, 4001)
    var_alpha = np.array(
        [
            np.linalg.inv(design_information([w], [1.0], alpha, theta))[1, 1]
            for w in omegas
        ]
    )
    d = 1 - 2 * alpha * np.cos(omegas) + alpha**2
    np.testing.assert_allclose(
        var_alpha, d**3 / (theta**2 * np.sin(omegas) ** 2), rtol=1e-6
    )
    t_star = (np.sqrt((1 + alpha**2) ** 2 + 12 * alpha**2) - (1 + alpha**2)) / (
        2 * alpha
    )
    assert abs(omegas[np.argmin(var_alpha)] - np.arccos(t_star)) < 2e-3
