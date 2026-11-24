import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from mmm_design import geometric_adstock, hill, transfer_function

alphas = st.floats(min_value=0.0, max_value=0.99)
positive = st.floats(min_value=1e-3, max_value=1e3)


@given(alpha=alphas, lag=st.integers(min_value=0, max_value=40))
def test_adstock_of_impulse_is_alpha_power(alpha, lag):
    impulse = np.zeros(50)
    impulse[0] = 1.0
    adstock = geometric_adstock(impulse, alpha)
    np.testing.assert_allclose(adstock[lag], alpha**lag, rtol=1e-12, atol=1e-300)


@given(alpha=alphas, level=positive)
def test_stationary_initial_condition_gives_constant_adstock(alpha, level):
    x = np.full(30, level)
    adstock = geometric_adstock(x, alpha, initial=level / (1 - alpha))
    np.testing.assert_allclose(adstock, level / (1 - alpha), rtol=1e-10)


def test_adstock_filters_last_axis_of_a_panel():
    rng = np.random.default_rng(0)
    x = rng.gamma(2.0, size=(3, 40))
    stacked = np.stack([geometric_adstock(row, 0.6) for row in x])
    np.testing.assert_allclose(geometric_adstock(x, 0.6), stacked)


@given(half_saturation=positive, shape=st.floats(min_value=0.2, max_value=8.0))
def test_hill_is_one_half_at_half_saturation(half_saturation, shape):
    np.testing.assert_allclose(hill(half_saturation, half_saturation, shape), 0.5)


def test_hill_limits():
    assert hill(0.0, 2.0, 1.5) == 0.0
    assert hill(1e12, 2.0, 1.5) > 1 - 1e-12
    # Linear regime: S(a) ~ a / K for small a when s = 1.
    a = 1e-6
    np.testing.assert_allclose(hill(a, 3.0, 1.0), a / 3.0, rtol=1e-5)


@given(alpha=alphas)
def test_transfer_function_at_zero_frequency(alpha):
    np.testing.assert_allclose(transfer_function(0.0, alpha), 1 / (1 - alpha))


def test_transfer_function_matches_filter_on_a_sinusoid():
    # Steady-state response of the AR(1) filter to cos(omega t) is
    # |H| cos(omega t + arg H); check it after the transient has died out.
    alpha, omega = 0.7, 2 * np.pi / 13
    t = np.arange(400)
    x = np.cos(omega * t)
    h = transfer_function(omega, alpha)
    expected = np.abs(h) * np.cos(omega * t + np.angle(h))
    np.testing.assert_allclose(
        geometric_adstock(x, alpha)[200:], expected[200:], atol=1e-12
    )
