"""Media transforms of the reference model: geometric adstock and Hill saturation.

Plain NumPy versions. They are the ground truth the JAX and PPL implementations
are tested against, so they favour clarity over speed.
"""

import numpy as np
from scipy.signal import lfilter


def geometric_adstock(x, alpha, initial=0.0):
    """Return A_t = sum_{l>=0} alpha**l * x_{t-l}, filtering along the last axis.

    ``initial`` is the adstock carried into the first week (A_{-1}). Using the
    stationary level x_bar / (1 - alpha) instead of 0 removes the burn-in
    transient when the series starts mid-history.
    """
    x = np.asarray(x, dtype=float)
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    # A_t - alpha * A_{t-1} = x_t is an AR(1) filter; zi sets A_{-1}.
    zi = np.full(x.shape[:-1] + (1,), alpha * initial)
    adstock, _ = lfilter([1.0], [1.0, -alpha], x, axis=-1, zi=zi)
    return adstock


def hill(a, half_saturation, shape):
    """Hill saturation S(a; K, s) = a**s / (a**s + K**s), for a >= 0."""
    a = np.asarray(a, dtype=float)
    if half_saturation <= 0 or shape <= 0:
        raise ValueError("half_saturation and shape must be positive")
    # Written as 1 / (1 + (K/a)**s) to avoid overflow of a**s for large a.
    safe_a = np.where(a > 0, a, 1.0)
    with np.errstate(over="ignore"):
        ratio = np.where(a > 0, half_saturation / safe_a, np.inf)
        return 1.0 / (1.0 + ratio**shape)


def transfer_function(omega, alpha):
    """Frequency response H_alpha(omega) = 1 / (1 - alpha * exp(-i omega))."""
    omega = np.asarray(omega, dtype=float)
    return 1.0 / (1.0 - alpha * np.exp(-1j * omega))
