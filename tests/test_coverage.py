import numpy as np

from mmm_design.coverage import posterior_summary, task_data, tasks


def config():
    return {
        "seed": 1,
        "calendars": ["a"],
        "n_weeks": 8,
        "x_bar": 10.0,
        "contribution": 20.0,
        "shape": 2.0,
        "noise_sd": 5.0,
        "grid": {"alpha": [0.3, 0.7], "ratio": [1.0]},
        "nuisance": {"trend": True, "n_fourier": 0},
        "gamma": [100.0, 0.0],
        "replications": 3,
    }


def test_tasks_and_data_are_reproducible():
    cfg = config()
    assert len(tasks(cfg)) == 6
    spend = {"a": 10.0 * np.linspace(0.5, 1.5, 8)}
    x1, y1, g1 = task_data(cfg, 4, spend)
    x2, y2, g2 = task_data(cfg, 4, spend)
    np.testing.assert_array_equal(y1, y2)
    assert g1 == g2 > 0
    assert not np.array_equal(y1, task_data(cfg, 5, spend)[1])


def test_posterior_summary_quantiles():
    row = posterior_summary(np.arange(101.0))
    assert row["g_q05"] == 5.0 and row["g_q50"] == 50.0 and row["g_q95"] == 95.0
