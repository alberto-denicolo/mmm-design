"""Public functions of mmm-design.

Spend is given in any currency; every function divides each channel by its
mean, so carryover, shape and operating point are the only parameters that
matter for the shape of the information, and effect size and noise only
scale it. Spend before the data starts is taken to be at its mean.

The model is the one of the papers: for every channel, geometric adstock with
carryover ``alpha`` and Hill saturation with shape ``shape``, the mean
adstock sitting at ``ratio`` times the half-saturation point; an intercept,
a trend, Fourier terms and any controls are profiled out. The target is the
long-run marginal ROAS of each channel at its mean spend.

These functions need the ``jax`` extra: ``pip install "mmm-design[jax]"``.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "ChannelPrior",
    "MODERATE_PRIOR",
    "VAGUE_PRIOR",
    "fisher_information",
    "optimal_flighting",
    "identifiability_index",
    "price_of_information",
    "InformationResult",
    "FlightingResult",
    "IndexResult",
    "PriceResult",
]


@dataclass(frozen=True)
class ChannelPrior:
    """Prior of one channel's carryover, shape and operating point.

    ``alpha`` is a beta distribution given by mean and sd; ``shape`` and
    ``ratio`` are log-normal, given by median and log sd. A prior with all sds
    near zero is a point: the design is then local.
    """

    alpha: tuple[float, float] = (0.5, 0.12)
    shape: tuple[float, float] = (2.0, 0.3)
    ratio: tuple[float, float] = (1.0, 0.35)

    @classmethod
    def point(cls, alpha, shape, ratio):
        return cls((alpha, 1e-4), (shape, 1e-4), (ratio, 1e-4))

    def draw(self, n, rng):
        """Draws of (alpha, shape, ratio), each of shape (n,)."""
        m, sd = self.alpha
        k = m * (1 - m) / sd**2 - 1
        alpha = np.clip(rng.beta(m * k, (1 - m) * k, n), 0.02, 0.95)
        shape = self.shape[0] * np.exp(self.shape[1] * rng.normal(size=n))
        ratio = self.ratio[0] * np.exp(self.ratio[1] * rng.normal(size=n))
        return alpha, shape, ratio


MODERATE_PRIOR = ChannelPrior()
VAGUE_PRIOR = ChannelPrior((0.5, 0.2), (2.0, 0.6), (1.0, 0.8))


@dataclass
class InformationResult:
    """Fisher information of a spend history.

    ``matrix`` is the information about (log beta, K, s, alpha) of every
    channel in turn, after the nuisance terms are profiled out;
    ``roas_relative_sd`` is the Cramer-Rao standard deviation of each
    channel's long-run marginal ROAS over its value.
    """

    matrix: np.ndarray
    roas_relative_sd: np.ndarray
    channels: list


@dataclass
class FlightingResult:
    """Calendar that minimises the prior mean of log Var(g) / g^2."""

    calendar: np.ndarray
    expected_log_variance: float


@dataclass
class IndexResult:
    """Identifiability index of each channel's spend history."""

    channels: list
    index: np.ndarray
    sd_ratio: np.ndarray
    best_calendars: dict = field(repr=False)

    def to_frame(self):
        """The index as a pandas DataFrame (needs pandas)."""
        import pandas as pd

        return pd.DataFrame(
            {"channel": self.channels, "index": self.index, "sd_ratio": self.sd_ratio}
        )


@dataclass
class PriceResult:
    """Cheapest calendar of a family that reaches a target precision."""

    amplitude: float
    weekly_revenue_loss: float
    relative_sd: float
    calendar: np.ndarray


def _as_matrix(spend):
    """(T, C) float array, channel names and per-channel means."""
    names = None
    if hasattr(spend, "columns"):
        names = [str(c) for c in spend.columns]
        spend = spend.to_numpy()
    x = np.asarray(spend, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if names is None:
        names = [f"channel_{i}" for i in range(x.shape[1])]
    means = x.mean(axis=0)
    if np.any(means <= 0):
        raise ValueError("every channel needs positive mean spend")
    return x / means, names


def _per_channel(value, n_channels):
    value = np.broadcast_to(np.asarray(value, dtype=float), (n_channels,))
    return np.array(value)


def _basis(n_weeks, controls, trend, n_fourier):
    from mmm_design.identifiability import nuisance_basis

    if controls is not None and hasattr(controls, "to_numpy"):
        controls = controls.to_numpy()
    return nuisance_basis(n_weeks, controls, trend, n_fourier)


def fisher_information(
    spend,
    alpha,
    shape,
    ratio,
    contribution=1.0,
    noise_sd=1.0,
    controls=None,
    trend=True,
    n_fourier=2,
):
    """Fisher information of a spend history in the multichannel Hill model.

    Parameters
    ----------
    spend : array_like or DataFrame
        Weekly spend, shape (T,) for one channel or (T, C), or a DataFrame
        with one column per channel, such as ``X[mmm.channel_columns]`` of a
        PyMC-Marketing model.
    alpha : float or array_like
        Carryover of geometric adstock, one value or one per channel.
    shape : float or array_like
        Hill exponent, one value or one per channel.
    ratio : float or array_like
        Mean adstock over the half-saturation point; 1 means the channel runs
        at half its saturation level.
    contribution : float or array_like, default 1.0
        Weekly sales due to each channel at its mean spend.
    noise_sd : float, default 1.0
        Standard deviation of weekly sales noise.
    controls : array_like or DataFrame, optional
        Regressors of shape (T, k) profiled out with the other nuisance terms.
    trend : bool, default True
        Profile out a linear trend.
    n_fourier : int, default 2
        Number of Fourier pairs of period 52 weeks to profile out.

    Returns
    -------
    InformationResult
        Information matrix and Cramer-Rao relative sd of each marginal ROAS.
    """
    import jax
    import jax.numpy as jnp

    from mmm_design.identifiability import channel_parameters, mean_sales

    x, names = _as_matrix(spend)
    n_weeks, n_ch = x.shape
    params = channel_parameters(
        _per_channel(alpha, n_ch), _per_channel(shape, n_ch), _per_channel(ratio, n_ch)
    )
    contrib = jnp.asarray(_per_channel(contribution, n_ch))
    params = params.at[:, 0].multiply(contrib)
    q = jnp.asarray(_basis(n_weeks, controls, trend, n_fourier))
    spend_j = jnp.asarray(x.T)
    x_bar = jnp.ones(n_ch)

    def mean(theta):
        p = theta.reshape(n_ch, 4)
        p = p.at[:, 0].set(jnp.exp(p[:, 0]))
        return mean_sales(spend_j, p, x_bar)

    theta = params.at[:, 0].set(jnp.log(params[:, 0])).reshape(-1)
    jac = jax.jacfwd(mean)(theta)
    jac = jac - q @ (q.T @ jac)
    info = np.asarray(jac.T @ jac) / noise_sd**2

    from mmm_design.identifiability import relative_variances

    rel = np.asarray(relative_variances(spend_j, params, x_bar, q)) * noise_sd**2
    return InformationResult(matrix=info, roas_relative_sd=np.sqrt(rel), channels=names)


def _optimise_calendar(value_and_grad, start, cap, iterations, restarts, rng):
    """Projected gradient over a calendar with mean 1 and 0 <= x <= cap."""
    from mmm_design.design import project_to_budget

    n_weeks = start.shape[0]
    starts = [start] + [
        project_to_budget(1 + 0.5 * rng.normal(size=n_weeks), 1.0, cap)
        for _ in range(restarts)
    ]
    best_f, best_x = np.inf, None
    for x in starts:
        x = project_to_budget(np.asarray(x, dtype=float), 1.0, cap)
        f, g = value_and_grad(x)
        step = 0.05
        for _ in range(iterations):
            g = np.asarray(g)
            scale = np.abs(g).max()
            if not np.isfinite(scale) or scale == 0:
                break
            for _ in range(25):
                cand = project_to_budget(x - step * g / scale, 1.0, cap)
                fc, gc = value_and_grad(cand)
                if fc < f:
                    x, f, g, step = cand, fc, gc, step * 1.2
                    break
                step *= 0.5
            else:
                break
        if f < best_f:
            best_f, best_x = f, x
    return best_x, best_f


def _channel_criterion(spend, channel, priors, n_draws, q, rng):
    """E_prior log V_c as a function of channel c's calendar, with its gradient."""
    import jax
    import jax.numpy as jnp

    from mmm_design.identifiability import channel_parameters, relative_variances

    n_ch = spend.shape[0]
    draws = [p.draw(n_draws, rng) for p in priors]
    alpha = np.stack([d[0] for d in draws], axis=1)
    shape = np.stack([d[1] for d in draws], axis=1)
    ratio = np.stack([d[2] for d in draws], axis=1)
    params = channel_parameters(alpha, shape, ratio)
    x_bar = jnp.ones(n_ch)
    base = jnp.asarray(spend)

    def log_v(full):
        return jnp.log(
            jax.vmap(lambda p: relative_variances(full, p, x_bar, q))(params)
        )

    @jax.jit
    def objective(x_c):
        return jnp.mean(log_v(base.at[channel].set(x_c))[:, channel])

    vg = jax.jit(jax.value_and_grad(objective))

    def value_and_grad(x_c):
        f, g = vg(jnp.asarray(x_c))
        return float(f), np.asarray(g)

    return objective, value_and_grad


def optimal_flighting(
    n_weeks,
    prior=MODERATE_PRIOR,
    spend_cap=2.0,
    controls=None,
    trend=True,
    n_fourier=2,
    other_spend=None,
    other_priors=None,
    contribution=1.0,
    noise_sd=1.0,
    draws=32,
    iterations=300,
    restarts=3,
    seed=0,
):
    """Spend calendar of one channel that is best on average over the prior.

    Minimises the prior mean of the log Cramer-Rao relative variance of the
    channel's long-run marginal ROAS over calendars with mean 1 and spend
    between 0 and ``spend_cap`` times the mean.

    Parameters
    ----------
    n_weeks : int
        Length of the calendar.
    prior : ChannelPrior, default MODERATE_PRIOR
        Prior of the channel's carryover, shape and operating point; use
        ``ChannelPrior.point`` for a local design.
    spend_cap : float, default 2.0
        Largest weekly spend as a multiple of the mean.
    controls : array_like or DataFrame, optional
        Regressors of shape (T, k) profiled out with the other nuisance terms.
    trend : bool, default True
        Profile out a linear trend.
    n_fourier : int, default 2
        Number of Fourier pairs of period 52 weeks to profile out.
    other_spend : array_like or DataFrame, optional
        Spend of the other channels, shape (T, C - 1), kept as it is.
    other_priors : list of ChannelPrior, optional
        Priors of the other channels; the moderate prior by default.
    contribution : float, default 1.0
        Weekly sales due to the channel at its mean spend.
    noise_sd : float, default 1.0
        Standard deviation of weekly sales noise.
    draws : int, default 32
        Prior draws averaged in the criterion.
    iterations : int, default 300
        Iterations of projected gradient from each start.
    restarts : int, default 3
        Random starts besides a slow sine wave.
    seed : int, default 0
        Seed of the prior draws and the random starts.

    Returns
    -------
    FlightingResult
        The calendar, as multiples of mean spend, and the criterion there.
        ``contribution`` and ``noise_sd`` shift the criterion, not the
        calendar.
    """
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    if other_spend is not None:
        others, _ = _as_matrix(other_spend)
        spend = np.vstack([np.ones(n_weeks), others.T])
        priors = [prior] + list(other_priors or [MODERATE_PRIOR] * others.shape[1])
    else:
        spend = np.ones((1, n_weeks))
        priors = [prior]
    q = jnp.asarray(_basis(n_weeks, controls, trend, n_fourier))
    _, value_and_grad = _channel_criterion(spend, 0, priors, draws, q, rng)
    start = 1 + 0.5 * np.sin(2 * np.pi * np.arange(n_weeks) / n_weeks)
    best, value = _optimise_calendar(
        value_and_grad, start, spend_cap, iterations, restarts, rng
    )
    shift = 2 * np.log(noise_sd / contribution)
    return FlightingResult(calendar=best, expected_log_variance=value + shift)


def identifiability_index(
    spend,
    priors: ChannelPrior | Sequence[ChannelPrior] = MODERATE_PRIOR,
    controls=None,
    trend=True,
    n_fourier=2,
    spend_cap_min=2.0,
    draws_design=32,
    draws_evaluation=200,
    iterations=300,
    restarts=3,
    seed=0,
):
    """How much less informative each channel's history is than the best calendar.

    For channel c the index is exp(E log V_c(history) - E log V_c(best)),
    where V_c is the Cramer-Rao relative variance of its long-run marginal
    ROAS and the best calendar of channel c has the same mean and spend
    between 0 and max(``spend_cap_min``, historical max / mean), the other
    channels kept at their history. The index does not depend on effect
    sizes or noise.

    Parameters
    ----------
    spend : array_like or DataFrame
        Weekly spend, shape (T,) for one channel or (T, C), or a DataFrame
        with one column per channel, such as ``X[mmm.channel_columns]`` of a
        PyMC-Marketing model.
    priors : ChannelPrior or list of ChannelPrior, default MODERATE_PRIOR
        One prior for all channels or one per channel.
    controls : array_like or DataFrame, optional
        Regressors of shape (T, k) profiled out with the other nuisance terms.
    trend : bool, default True
        Profile out a linear trend.
    n_fourier : int, default 2
        Number of Fourier pairs of period 52 weeks to profile out.
    spend_cap_min : float, default 2.0
        Smallest spend cap, as a multiple of mean spend, of the best calendar.
    draws_design : int, default 32
        Prior draws used to find the best calendar.
    draws_evaluation : int, default 200
        Fresh prior draws used to evaluate the index.
    iterations : int, default 300
        Iterations of projected gradient from each start.
    restarts : int, default 3
        Random starts besides the history itself.
    seed : int, default 0
        Seed of the prior draws and the random starts.

    Returns
    -------
    IndexResult
        Index and its square root (``sd_ratio``) per channel, and the best
        calendars.
    """
    import jax.numpy as jnp

    x, names = _as_matrix(spend)
    n_weeks, n_ch = x.shape
    if isinstance(priors, ChannelPrior):
        priors = [priors] * n_ch
    rng = np.random.default_rng(seed)
    q = jnp.asarray(_basis(n_weeks, controls, trend, n_fourier))
    spend_c = x.T
    index, best = np.empty(n_ch), {}
    for c in range(n_ch):
        cap = max(spend_cap_min, float(spend_c[c].max()))
        _, value_and_grad = _channel_criterion(spend_c, c, priors, draws_design, q, rng)
        calendar, _ = _optimise_calendar(
            value_and_grad, spend_c[c].copy(), cap, iterations, restarts, rng
        )
        evaluate, _ = _channel_criterion(spend_c, c, priors, draws_evaluation, q, rng)
        hist = float(evaluate(jnp.asarray(spend_c[c])))
        opt = float(evaluate(jnp.asarray(calendar)))
        index[c] = np.exp(hist - opt)
        best[names[c]] = calendar
    return IndexResult(
        channels=names, index=index, sd_ratio=np.sqrt(index), best_calendars=best
    )


def price_of_information(
    target_relative_sd,
    n_weeks,
    alpha,
    shape,
    ratio,
    contribution,
    noise_sd,
    controls=None,
    trend=True,
    n_fourier=2,
    period=None,
    tail_weeks=52,
):
    """Weekly revenue lost by the cheapest sinusoidal calendar reaching a target.

    The calendar is 1 + a sin(2 pi t / period) times mean spend, and the
    amplitude a is the smallest that brings the Cramer-Rao relative sd of the
    marginal ROAS down to the target.

    Parameters
    ----------
    target_relative_sd : float
        Target sd of the marginal ROAS over its value.
    n_weeks : int
        Length of the calendar.
    alpha : float
        Carryover of geometric adstock.
    shape : float
        Hill exponent.
    ratio : float
        Mean adstock over the half-saturation point.
    contribution : float
        Weekly sales due to the channel at its mean spend.
    noise_sd : float
        Standard deviation of weekly sales noise.
    controls : array_like or DataFrame, optional
        Regressors of shape (T, k) profiled out with the other nuisance terms.
    trend : bool, default True
        Profile out a linear trend.
    n_fourier : int, default 2
        Number of Fourier pairs of period 52 weeks to profile out.
    period : float, optional
        Period of the sine wave in weeks; the length of the window by default,
        the slowest admissible variation, which the linear theory finds
        optimal.
    tail_weeks : int, default 52
        Weeks after the window over which carryover is counted in the loss.

    Returns
    -------
    PriceResult
        Amplitude, weekly revenue loss as a fraction of the channel's weekly
        contribution (negative where the channel sits on the convex part of
        its curve), the relative sd reached and the calendar.

    Raises
    ------
    ValueError
        If the target cannot be reached with amplitudes up to 1.
    """
    import jax.numpy as jnp

    from mmm_design.hill_model import (
        parameters_from_operating_point,
        relative_variance,
        revenue_loss,
    )

    params = parameters_from_operating_point(alpha, shape, ratio, 1.0, contribution)
    q = jnp.asarray(_basis(n_weeks, controls, trend, n_fourier))
    period = n_weeks if period is None else period
    wave = np.sin(2 * np.pi * np.arange(n_weeks) / period)

    def sd_at(a):
        x = jnp.asarray(1 + a * wave)
        return float(jnp.sqrt(relative_variance(x, params, 1.0, q, noise_sd)))

    best_sd = sd_at(1.0)
    if best_sd > target_relative_sd:
        raise ValueError(
            "the target is not reachable with this family: at full amplitude "
            f"the relative sd is {best_sd:.3f}"
        )
    lo, hi = 1e-4, 1.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if sd_at(mid) > target_relative_sd:
            lo = mid
        else:
            hi = mid
    x = 1 + hi * wave
    loss = float(revenue_loss(jnp.asarray(x), params, 1.0, tail_weeks, contribution))
    return PriceResult(
        amplitude=hi, weekly_revenue_loss=loss, relative_sd=sd_at(hi), calendar=x
    )
