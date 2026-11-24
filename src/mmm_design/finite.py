"""Exact finite-T information for the linear one-channel model with nuisance terms.

Model: y_t = Z_t' gamma + theta * A_t(alpha) + eps_t, t = 0, ..., T-1, where Z
holds intercept, trend and Fourier seasonality. Spend is written as deviations
u_t = x_t - x_bar from its mean; spend before the window is x_bar. In the
linear regime the level x_bar only shifts the adstock by a constant, which
the intercept absorbs, so only the deviations matter.
"""

import numpy as np


def nuisance_matrix(n_weeks, trend=True, n_fourier=0, period=52.0):
    """Columns: intercept, centred linear trend, n_fourier cos/sin pairs."""
    t = np.arange(n_weeks, dtype=float)
    cols = [np.ones(n_weeks)]
    if trend:
        cols.append((t - t.mean()) / n_weeks)
    for k in range(1, n_fourier + 1):
        cols.append(np.cos(2 * np.pi * k * t / period))
        cols.append(np.sin(2 * np.pi * k * t / period))
    return np.column_stack(cols)


def score_columns(u, alpha, theta):
    """Columns (A_t, theta * dA_t/dalpha) driven by deviations u, zero before t = 0."""
    u = np.asarray(u, dtype=float)
    adstock = np.empty_like(u)
    deriv = np.empty_like(u)
    a_prev = d_prev = 0.0
    for t, u_t in enumerate(u):
        # dA_t/dalpha = A_{t-1} + alpha * dA_{t-1}/dalpha
        d_prev = a_prev + alpha * d_prev
        a_prev = alpha * a_prev + u_t
        adstock[t], deriv[t] = a_prev, d_prev
    return np.column_stack([adstock, theta * deriv])


def information_finite(u, alpha, theta, nuisance):
    """Information about (theta, alpha), nuisance projected out, sigma = 1."""
    q, _ = np.linalg.qr(nuisance)
    w = score_columns(u, alpha, theta)
    resid = w - q @ (q.T @ w)
    return resid.T @ resid


def roas_variance_finite(u, alpha, theta, nuisance):
    """Cramer-Rao bound for g = theta / (1 - alpha), in units of sigma^2."""
    c = np.array([1.0 / (1.0 - alpha), theta / (1.0 - alpha) ** 2])
    return float(c @ np.linalg.solve(information_finite(u, alpha, theta, nuisance), c))


def sinusoid_calendar(n_weeks, period, phase=0.0):
    """Unit-amplitude cosine deviations; variance about 1/2."""
    return np.cos(2 * np.pi * np.arange(n_weeks) / period + phase)


def onoff_calendar(n_weeks, period, on_weeks, offset=0, level=1.0):
    """Periodic flights: spend ``level`` for ``on_weeks`` weeks, then 0, repeated.

    Week ``offset`` of the window is the first week of a flight. Levels are
    exact, so over a window that is not a whole number of periods the total
    budget depends on the offset; callers that compare calendars at equal
    budget must filter on ``x.sum()``.
    """
    if not 1 <= on_weeks < period:
        raise ValueError("need 1 <= on_weeks < period")
    t = (np.arange(n_weeks) - offset) % period
    return np.where(t < on_weeks, float(level), 0.0)
