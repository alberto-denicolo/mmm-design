"""Tasks and data of the coverage study, shared by every environment.

A task is (calendar, true carryover, true operating point, replication). Its
data depend only on the config and the task index, so every library is fitted
to exactly the same data sets and the comparisons between libraries are
paired.
"""

from itertools import product

import numpy as np

from mmm_design.calendars import load_design_calendars
from mmm_design.dgp import long_run_marginal_roas, simulate
from mmm_design.finite import nuisance_matrix

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def tasks(cfg):
    grid = cfg["grid"]
    return list(
        product(
            cfg["calendars"], grid["alpha"], grid["ratio"], range(cfg["replications"])
        )
    )


def nuisance(cfg):
    n = cfg["nuisance"]
    return nuisance_matrix(cfg["n_weeks"], n["trend"], n["n_fourier"])


def calendars(cfg, design, root):
    """Calendars rescaled to mean spend ``x_bar``."""
    loaded = load_design_calendars(design, root)
    return {
        name: cfg["x_bar"] * loaded[name] / loaded[name].mean()
        for name in cfg["calendars"]
    }


def task_data(cfg, index, spend):
    """Spend, sales and true long-run marginal ROAS of one task."""
    cal, alpha, ratio, _ = tasks(cfg)[index]
    x = spend[cal]
    rng = np.random.default_rng([cfg["seed"], index])
    y = simulate(
        x,
        alpha,
        cfg["shape"],
        ratio,
        cfg["contribution"],
        nuisance(cfg),
        cfg["gamma"],
        cfg["noise_sd"],
        rng,
    )
    g = long_run_marginal_roas(
        alpha, cfg["shape"], ratio, cfg["contribution"], x.mean()
    )
    return x, y, g


def posterior_summary(draws):
    """Mean, sd and quantiles of posterior draws of the target."""
    draws = np.asarray(draws).reshape(-1)
    q = np.quantile(draws, QUANTILES)
    row = {"g_mean": float(draws.mean()), "g_sd": float(draws.std())}
    row.update(
        {
            f"g_q{int(round(100 * p)):02d}": float(v)
            for p, v in zip(QUANTILES, q, strict=True)
        }
    )
    return row
