"""Frequency-domain information for the linear one-channel model.

Model: y_t = mu + theta * A_t(alpha) + eps_t, with geometric adstock A.
A design is a finite measure on (0, pi]: frequencies and the spend variance
placed at each. Notation follows the C-I draft (Section 2 and 4).
"""

import numpy as np

from mmm_design.transforms import transfer_function


def transfer_derivative(omega, alpha):
    """d/d alpha of H_alpha(omega) = exp(-i omega) / (1 - alpha exp(-i omega))**2."""
    e = np.exp(-1j * np.asarray(omega, dtype=float))
    return e / (1.0 - alpha * e) ** 2


def sensitivity(omega, alpha, theta):
    """v(omega) = (H_alpha, theta * dH_alpha/dalpha), shape (..., 2)."""
    return np.stack(
        [transfer_function(omega, alpha), theta * transfer_derivative(omega, alpha)],
        axis=-1,
    )


def roas_gradient(alpha, theta):
    """Gradient of g = theta / (1 - alpha) with respect to (theta, alpha)."""
    return np.array([1.0 / (1.0 - alpha), theta / (1.0 - alpha) ** 2])


def information_at(omega, alpha, theta):
    """Re(v v*) at one frequency: information per unit spend variance (sigma = 1)."""
    v = sensitivity(omega, alpha, theta)
    return np.real(np.outer(v, v.conj()))


def design_information(frequencies, weights, alpha, theta):
    return sum(
        w * information_at(f, alpha, theta)
        for f, w in zip(frequencies, weights, strict=True)
    )


def c_criterion(frequencies, weights, alpha, theta):
    """c' M(xi)^{-1} c: asymptotic T * Var(g_hat) / sigma^2 for the long-run ROAS."""
    m = design_information(frequencies, weights, alpha, theta)
    c = roas_gradient(alpha, theta)
    return float(c @ np.linalg.solve(m, c))


def equivalence_ratio(design_frequencies, design_weights, omegas, alpha, theta):
    """V * c' M^-1 M(omega) M^-1 c / Psi on a grid of omegas.

    By the general equivalence theorem for c-optimality the design is optimal
    on the grid's domain iff the ratio is <= 1 everywhere.
    """
    m_inv = np.linalg.inv(
        design_information(design_frequencies, design_weights, alpha, theta)
    )
    c = roas_gradient(alpha, theta)
    psi = c @ m_inv @ c
    total = float(np.sum(design_weights))
    u = m_inv @ c
    return np.array(
        [total * (u @ information_at(w, alpha, theta) @ u) / psi for w in omegas]
    )


def one_point_criterion(omega, alpha, mass=1.0):
    """Closed form of Psi(V delta_omega) (Theorem one-point); independent of theta."""
    omega = np.asarray(omega, dtype=float)
    d = 1.0 - 2.0 * alpha * np.cos(omega) + alpha**2
    return (d / ((1.0 - alpha) ** 2 * np.cos(omega / 2))) ** 2 / mass
