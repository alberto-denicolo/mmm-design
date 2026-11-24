"""Information about several channels in the linear model.

Model: y_t = Z_t' gamma + sum_c theta_c A_t(alpha_c; x_c) + eps_t. Each channel
contributes two parameters (theta_c, alpha_c) and its own long-run ROAS
g_c = theta_c / (1 - alpha_c). Notation follows the paper (Sections 3 and 4).
"""

import numpy as np

from mmm_design.finite import score_columns
from mmm_design.spectral import roas_gradient, sensitivity


def information_multichannel(spend_dev, alphas, thetas, nuisance):
    """Information about (theta_1, alpha_1, ..., theta_C, alpha_C), nuisance out.

    ``spend_dev`` has shape (C, T): deviations of each channel from its mean,
    with spend before the window at the mean. Units: sigma = 1.
    """
    spend_dev = np.atleast_2d(spend_dev)
    cols = [
        score_columns(u, a, t)
        for u, a, t in zip(spend_dev, alphas, thetas, strict=True)
    ]
    w = np.hstack(cols)
    q, _ = np.linalg.qr(nuisance)
    resid = w - q @ (q.T @ w)
    return resid.T @ resid


def roas_variances(info, alphas, thetas):
    """Cramer-Rao variances of each g_c from the joint information matrix."""
    inv = np.linalg.inv(info)
    out = []
    for k, (a, t) in enumerate(zip(alphas, thetas, strict=True)):
        c = roas_gradient(a, t)
        block = inv[2 * k : 2 * k + 2, 2 * k : 2 * k + 2]
        out.append(float(c @ block @ c))
    return np.array(out)


def asymptotic_information(omegas, cross_spectrum, alphas, thetas):
    """Limit of I_T / T for spend with cross-spectral density on a grid.

    ``omegas`` is a uniform grid on [-pi, pi) and ``cross_spectrum`` has shape
    (n_omega, C, C), Hermitian at each frequency, with the convention
    Cov(x_{c,t+h}, x_{c',t}) = int e^{i h omega} F_{c c'}(omega) d omega.
    """
    d_omega = omegas[1] - omegas[0]
    n_ch = len(alphas)
    v = np.zeros((len(omegas), 2 * n_ch, n_ch), dtype=complex)
    for k, (a, t) in enumerate(zip(alphas, thetas, strict=True)):
        v[:, 2 * k : 2 * k + 2, k] = sensitivity(omegas, a, t)
    # sum over frequencies of V F V^*, real part
    m = np.einsum("wik,wkl,wjl->ij", v, cross_spectrum, v.conj()) * d_omega
    return np.real(m)


def correlation_inflation(rho):
    """Variance inflation of each g_c for two channels with equal carryover and
    spend coherence rho at every frequency (Proposition in Section 3)."""
    return 1.0 / (1.0 - rho**2)
