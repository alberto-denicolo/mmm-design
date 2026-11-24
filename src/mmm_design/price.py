"""Revenue cost of spend variation and the small-amplitude information frontier.

Around an operating adstock level a_bar the channel contributes
beta * S(a_bar + delta). A calendar with the same budget changes expected
revenue by about beta * S''(a_bar) * Var(delta) / 2; the long-run marginal
ROAS g_m = beta * S'(a_bar) / (1 - alpha) plays the role of g in the linear
theory. Notation follows the paper (Section 5).
"""

import numpy as np

from mmm_design.transforms import hill


def hill_derivatives(a, half_saturation, shape):
    """(S, S', S'') of the Hill curve at a > 0, via z = s (log a - log K)."""
    a = np.asarray(a, dtype=float)
    s_val = hill(a, half_saturation, shape)
    sig_prime = s_val * (1.0 - s_val)
    first = sig_prime * shape / a
    second = shape * sig_prime / a**2 * (shape * (1.0 - 2.0 * s_val) - 1.0)
    return s_val, first, second


def inflection_point(half_saturation, shape):
    """Adstock level where S'' changes sign; None for shape <= 1 (always concave)."""
    if shape <= 1:
        return None
    return half_saturation * ((shape - 1.0) / (shape + 1.0)) ** (1.0 / shape)


def revenue_change(adstock, beta, half_saturation, shape, a_bar):
    """Average weekly change in channel revenue relative to constant adstock a_bar."""
    s_path = hill(np.asarray(adstock, dtype=float), half_saturation, shape)
    return float(beta * (np.mean(s_path) - hill(a_bar, half_saturation, shape)))


def quadratic_revenue_change(adstock, beta, half_saturation, shape, a_bar):
    """Second-order approximation beta * S''(a_bar) * mean((A - a_bar)^2) / 2."""
    _, _, second = hill_derivatives(a_bar, half_saturation, shape)
    delta = np.asarray(adstock, dtype=float) - a_bar
    return float(0.5 * beta * second * np.mean(delta**2))


def frontier_constant(omega0, alpha, beta, second_derivative):
    """kappa in  loss * T * Var(g_m) / sigma^2 = kappa  (concave case, S'' < 0).

    Optimal calendar: one sinusoid at the lowest admissible frequency omega0.
    """
    if second_derivative >= 0:
        raise ValueError("the frontier is defined where S'' < 0")
    d = 1.0 - 2.0 * alpha * np.cos(omega0) + alpha**2
    return (
        beta
        * abs(second_derivative)
        * d
        / (2.0 * (1.0 - alpha) ** 4 * np.cos(omega0 / 2) ** 2)
    )
