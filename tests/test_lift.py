import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mmm_design.lift import (
    capture_pulse,
    capture_step,
    meridian_capture,
    simulated_capture,
)


@given(
    alpha=st.floats(min_value=0.0, max_value=0.95),
    duration=st.integers(min_value=1, max_value=30),
    cooldown=st.integers(min_value=0, max_value=10),
)
def test_step_capture_matches_simulation(alpha, duration, cooldown):
    assert capture_step(alpha, duration, cooldown) == pytest.approx(
        simulated_capture(alpha, duration, cooldown), abs=1e-9
    )


def test_pulse_capture_matches_simulation():
    # a pulse is a one-week test measured over duration + cooldown weeks
    for alpha in (0.3, 0.7):
        assert capture_pulse(alpha, 4, 2) == pytest.approx(
            simulated_capture(alpha, 1, 5), abs=1e-12
        )


def test_step_captures_less_than_pulse_and_tends_to_one():
    alpha = 0.6
    d = np.arange(1, 40)
    assert np.all(capture_step(alpha, d) <= capture_pulse(alpha, d) + 1e-12)
    assert capture_step(alpha, 10_000) == pytest.approx(1.0, abs=1e-3)


def test_meridian_capture_follows_its_documentation():
    w = 0.5 ** np.arange(9)
    assert meridian_capture(1) == pytest.approx(1 / w.sum())
    assert meridian_capture(9) == pytest.approx(1.0)
    assert meridian_capture(12) == pytest.approx(
        1.0 + (0.5 ** np.arange(9, 12)).sum() / w.sum()
    )
