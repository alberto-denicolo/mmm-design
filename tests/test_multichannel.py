import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mmm_design.finite import nuisance_matrix
from mmm_design.multichannel import (
    asymptotic_information,
    correlation_inflation,
    information_multichannel,
    roas_variances,
)
from mmm_design.spectral import sensitivity

OMEGAS = np.linspace(-np.pi, np.pi, 4001, endpoint=False)


def ar1_spectrum(phi):
    return 1 / (2 * np.pi) / np.abs(1 - phi * np.exp(-1j * OMEGAS)) ** 2


def coherent_pair(phi, rho):
    f = ar1_spectrum(phi)
    corr = np.array([[1.0, rho], [rho, 1.0]])
    return f[:, None, None] * corr[None, :, :]


@given(
    alpha=st.floats(min_value=0.05, max_value=0.9),
    theta1=st.floats(min_value=0.2, max_value=5.0),
    theta2=st.floats(min_value=0.2, max_value=5.0),
    rho=st.floats(min_value=-0.95, max_value=0.95),
)
@settings(max_examples=40)
def test_equal_carryover_inflation_is_one_over_one_minus_rho_squared(
    alpha, theta1, theta2, rho
):
    # Proposition (correlated channels): any effect sizes, equal alpha
    info = asymptotic_information(
        OMEGAS, coherent_pair(0.5, rho), [alpha, alpha], [theta1, theta2]
    )
    alone = asymptotic_information(
        OMEGAS, coherent_pair(0.5, 0.0), [alpha, alpha], [theta1, theta2]
    )
    ratio = roas_variances(info, [alpha] * 2, [theta1, theta2]) / roas_variances(
        alone, [alpha] * 2, [theta1, theta2]
    )
    np.testing.assert_allclose(ratio, correlation_inflation(rho), rtol=1e-8)


def test_asymptotic_information_single_channel_matches_spectral_integral():
    f = ar1_spectrum(0.4)
    info = asymptotic_information(OMEGAS, f[:, None, None], [0.6], [1.5])
    v = sensitivity(OMEGAS, 0.6, 1.5)
    direct = np.real(np.einsum("wi,wj,w->ij", v, v.conj(), f)) * (OMEGAS[1] - OMEGAS[0])
    np.testing.assert_allclose(info, direct, rtol=1e-12)


def test_finite_sample_inflation_matches_asymptotic_factor():
    rng = np.random.default_rng(3)
    n, rho, alpha = 5000, 0.8, 0.5
    e = rng.normal(size=(2, n + 200))
    x1 = np.zeros(n + 200)
    x2 = np.zeros(n + 200)
    common = np.sqrt(1 - rho**2)
    for t in range(1, n + 200):
        x1[t] = 0.5 * x1[t - 1] + e[0, t]
        x2[t] = 0.5 * x2[t - 1] + rho * e[0, t] + common * e[1, t]
    u = np.stack([x1[200:], x2[200:]])
    z = nuisance_matrix(n, trend=False)
    joint = roas_variances(
        information_multichannel(u, [alpha] * 2, [1.0, 2.0], z), [alpha] * 2, [1.0, 2.0]
    )
    alone = np.array(
        [
            roas_variances(
                information_multichannel(u[k : k + 1], [alpha], [t], z), [alpha], [t]
            )[0]
            for k, t in enumerate([1.0, 2.0])
        ]
    )
    np.testing.assert_allclose(joint / alone, correlation_inflation(rho), rtol=0.1)


def test_same_frequency_calendars_leave_channels_unidentified():
    # Proposition (rank): two channels at one frequency give rank-2 information
    n = 104
    t = np.arange(n)
    z = nuisance_matrix(n, trend=True, n_fourier=2)
    alphas, thetas = [0.3, 0.7], [1.0, 1.0]

    def variances(periods, phases):
        u = np.stack(
            [
                np.cos(2 * np.pi * t / p + ph)
                for p, ph in zip(periods, phases, strict=True)
            ]
        )
        u -= u.mean(1, keepdims=True)
        u /= np.sqrt(np.mean(u**2, 1, keepdims=True))
        info = information_multichannel(u, alphas, thetas, z)
        return roas_variances(info, alphas, thetas) * n

    same = variances([93, 93], [0.0, np.pi / 2])
    distinct = variances([104, 104 / 3], [0.0, 0.0])
    # not exactly singular at finite T (edge effects), but far worse
    assert np.all(same > 10 * distinct)


@pytest.mark.parametrize("alpha_low, alpha_high", [(0.2, 0.5), (0.3, 0.8), (0.6, 0.9)])
def test_log_criterion_has_increasing_differences(alpha_low, alpha_high):
    # Supermodularity used in the assignment theorem
    from mmm_design.spectral import one_point_criterion

    w_low, w_high = 0.3, 1.1
    lhs = np.log(one_point_criterion(w_high, alpha_high)) - np.log(
        one_point_criterion(w_low, alpha_high)
    )
    rhs = np.log(one_point_criterion(w_high, alpha_low)) - np.log(
        one_point_criterion(w_low, alpha_low)
    )
    assert lhs > rhs
