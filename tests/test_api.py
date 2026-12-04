import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import mmm_design as md
from mmm_design.design import project_to_budget
from mmm_design.hill_model import parameters_from_operating_point, relative_variance
from mmm_design.identifiability import nuisance_basis


def history(n_weeks=104, seed=0):
    rng = np.random.default_rng(seed)
    steady = 10 + 2 * rng.normal(size=n_weeks)
    bursty = np.where(np.arange(n_weeks) % 16 < 6, 25.0, 2.0)
    return pd.DataFrame({"tv": steady, "search": bursty})


def test_information_matches_the_one_channel_model():
    x = history()["tv"].to_numpy()
    res = md.fisher_information(
        x, alpha=0.4, shape=2.0, ratio=0.8, contribution=20, noise_sd=5
    )
    params = parameters_from_operating_point(0.4, 2.0, 0.8, 1.0, 20.0)
    q = jnp.asarray(nuisance_basis(len(x)))
    ref = relative_variance(jnp.asarray(x / x.mean()), params, 1.0, q, 5.0)
    assert np.isclose(res.roas_relative_sd[0], np.sqrt(ref), rtol=1e-8)
    assert res.matrix.shape == (4, 4)
    assert np.allclose(res.matrix, res.matrix.T)
    assert np.linalg.eigvalsh(res.matrix).min() > -1e-8 * np.abs(res.matrix).max()


def test_information_scales_and_keeps_channel_names():
    data = history()
    a = md.fisher_information(data, alpha=[0.5, 0.3], shape=2, ratio=1, noise_sd=1)
    b = md.fisher_information(data, alpha=[0.5, 0.3], shape=2, ratio=1, noise_sd=3)
    assert a.channels == ["tv", "search"]
    assert np.allclose(b.roas_relative_sd, 3 * a.roas_relative_sd)
    assert np.allclose(b.matrix, a.matrix / 9)


def test_information_rejects_a_channel_without_spend():
    with pytest.raises(ValueError):
        md.fisher_information(np.zeros(20), alpha=0.5, shape=2, ratio=1)


def test_optimal_flighting_respects_budget_and_beats_a_flat_wave():
    res = md.optimal_flighting(40, iterations=40, restarts=1, draws=8)
    assert np.isclose(res.calendar.mean(), 1.0)
    assert res.calendar.min() >= 0 and res.calendar.max() <= 2.0 + 1e-12
    gentle = 1 + 0.1 * np.sin(2 * np.pi * np.arange(40) / 40)
    sd_best = md.fisher_information(res.calendar, 0.5, 2.0, 1.0).roas_relative_sd[0]
    sd_gentle = md.fisher_information(gentle, 0.5, 2.0, 1.0).roas_relative_sd[0]
    assert sd_best < sd_gentle
    shifted = md.optimal_flighting(
        40, iterations=40, restarts=1, draws=8, contribution=2.0, noise_sd=1.0
    )
    assert np.isclose(
        shifted.expected_log_variance, res.expected_log_variance - 2 * np.log(2.0)
    )


def test_optimal_flighting_with_other_channels():
    others = history(40)[["search"]]
    res = md.optimal_flighting(
        40, other_spend=others, iterations=20, restarts=0, draws=8
    )
    assert np.isclose(res.calendar.mean(), 1.0)


def test_identifiability_index_ranks_a_steady_history_as_worse():
    res = md.identifiability_index(
        history(), draws_design=8, draws_evaluation=32, iterations=30, restarts=0
    )
    frame = res.to_frame()
    assert list(frame.channel) == ["tv", "search"]
    assert np.all(res.index > 0.9)
    assert res.index[0] > res.index[1]
    assert np.allclose(res.sd_ratio**2, res.index)
    assert set(res.best_calendars) == {"tv", "search"}


def test_price_of_information_meets_the_target_and_grows_with_precision():
    loose = md.price_of_information(0.6, 104, 0.5, 2.0, 1.0, 20.0, 5.0)
    tight = md.price_of_information(0.45, 104, 0.5, 2.0, 1.0, 20.0, 5.0)
    assert np.isclose(loose.relative_sd, 0.6, rtol=1e-3)
    assert np.isclose(tight.relative_sd, 0.45, rtol=1e-3)
    assert tight.amplitude > loose.amplitude
    assert tight.weekly_revenue_loss > loose.weekly_revenue_loss > 0
    with pytest.raises(ValueError):
        md.price_of_information(0.01, 104, 0.5, 2.0, 1.0, 20.0, 5.0)


@given(
    st.lists(st.floats(-5, 10), min_size=3, max_size=40),
    st.floats(0.2, 1.5),
    st.floats(1.6, 4.0),
)
@settings(max_examples=50, deadline=None)
def test_projection_has_the_mean_and_the_bounds(values, mean, cap):
    x = project_to_budget(np.array(values), mean, cap)
    assert np.isclose(x.mean(), mean, atol=1e-9)
    assert x.min() >= 0 and x.max() <= cap


def test_channel_prior_draws():
    rng = np.random.default_rng(0)
    alpha, shape, ratio = md.MODERATE_PRIOR.draw(4000, rng)
    assert abs(alpha.mean() - 0.5) < 0.01
    assert abs(np.median(shape) - 2.0) < 0.05
    point = md.ChannelPrior.point(0.3, 1.5, 0.8).draw(10, rng)
    assert np.allclose(point[0], 0.3, atol=1e-3)
