"""Data from the reference one-channel model, in NumPy only.

y_t = Z_t' gamma + beta S(A_t; K, s) + eps_t, with Z the intercept, trend and
Fourier columns of ``mmm_design.finite.nuisance_matrix``, geometric adstock
started at its stationary level and Hill saturation. Parameters are given by
the carryover alpha, the shape s, the operating point r = a_bar / K and the
weekly channel contribution c = beta S(a_bar), as in the design study.
Shared by every environment, so that each library is fitted to the same data.
"""

import numpy as np


def hill(a, half_sat, shape):
    return a**shape / (a**shape + half_sat**shape)


def hill_slope(a, half_sat, shape):
    """dS/da of the Hill curve."""
    return (
        shape * a ** (shape - 1) * half_sat**shape / (a**shape + half_sat**shape) ** 2
    )


def adstock(x, alpha, x_bar):
    """Geometric adstock with stationary carry-in x_bar / (1 - alpha)."""
    out = np.empty(len(x))
    level = x_bar / (1.0 - alpha)
    for t, x_t in enumerate(x):
        level = alpha * level + x_t
        out[t] = level
    return out


def natural_parameters(alpha, shape, ratio, contribution, x_bar):
    """(beta, K, s, alpha) from the operating-point parametrisation."""
    a_bar = x_bar / (1.0 - alpha)
    half_sat = a_bar / ratio
    beta = contribution / hill(a_bar, half_sat, shape)
    return beta, half_sat, shape, alpha


def long_run_marginal_roas(alpha, shape, ratio, contribution, x_bar):
    """beta S'(a_bar) / (1 - alpha): revenue from a permanent unit rise in spend."""
    beta, half_sat, shape, alpha = natural_parameters(
        alpha, shape, ratio, contribution, x_bar
    )
    return beta * hill_slope(x_bar / (1.0 - alpha), half_sat, shape) / (1.0 - alpha)


def simulate(x, alpha, shape, ratio, contribution, nuisance, gamma, noise_sd, rng):
    """Sales for spend calendar x; x_bar is the mean of x."""
    x = np.asarray(x, dtype=float)
    beta, half_sat, shape, alpha = natural_parameters(
        alpha, shape, ratio, contribution, x.mean()
    )
    media = beta * hill(adstock(x, alpha, x.mean()), half_sat, shape)
    return nuisance @ np.asarray(gamma) + media + noise_sd * rng.normal(size=len(x))
