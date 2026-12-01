import numpy as np
import pandas as pd

from mmm_design.calendars import load_design_calendars


def test_calendars_are_rescaled_and_shrunk(tmp_path):
    weeks = pd.Index(range(4), name="week")
    pd.DataFrame({"a": [0.0, 2.0, 0.0, 2.0]}, index=weeks).to_csv(tmp_path / "c.csv")
    pd.DataFrame({"b": [1.0, 1.0, 1.0, 1.0]}, index=weeks).to_csv(tmp_path / "e.csv")
    design = {
        "calendars_from": "c.csv",
        "x_bar": 0.5,
        "shrunk_calendars": ["a"],
        "amplitudes": [0.1],
    }
    cal = load_design_calendars(design, tmp_path, extra_csv="e.csv")
    np.testing.assert_allclose(cal["a"], [0.0, 1.0, 0.0, 1.0])
    np.testing.assert_allclose(cal["a, amplitude 0.1"], [0.45, 0.55, 0.45, 0.55])
    np.testing.assert_allclose(cal["b"], 0.5)
    assert set(load_design_calendars(design, tmp_path, extra_csv="none.csv")) == {
        "a",
        "a, amplitude 0.1",
    }
