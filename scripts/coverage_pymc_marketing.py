"""Coverage study, PyMC-Marketing: its default model on reference-model data.

Default priors, geometric adstock and logistic saturation, the same trend and
Fourier controls as the data, and the default data-derived target scale, as
a user would fit it. The long-run marginal ROAS is read from each posterior
draw: the adstock is normalised, so a permanent change of spend moves the
adstock by the same amount, and the marginal ROAS is the slope of the
saturation curve at the mean spend, in original units. Runs in the pymc
environment, split into shards.

    python scripts/coverage_pymc_marketing.py --shard 0 --n-shards 1
"""

import argparse
import logging
import time
import warnings
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

from mmm_design.coverage import calendars, nuisance, posterior_summary, task_data, tasks
from mmm_design.meta import Timer, load_config, write_meta

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = ["adstock_alpha", "saturation_lam", "saturation_beta", "y_sigma"]


def build_model(x, cfg):
    """Default model on one calendar; the target scale is set per data set."""
    n = len(x)
    controls = nuisance(cfg)[:, 1:]
    names = [f"control_{j}" for j in range(controls.shape[1])]
    frame = pd.DataFrame(controls, columns=names)
    frame.insert(0, "spend", x)
    frame.insert(0, "date", pd.date_range("2024-01-07", periods=n, freq="W-SUN"))
    mmm = MMM(
        date_column="date",
        channel_columns=["spend"],
        control_columns=names,
        adstock=GeometricAdstock(l_max=cfg["pymc_marketing"]["l_max"]),
        saturation=LogisticSaturation(),
    )
    mmm.build_model(frame, pd.Series(np.ones(n), name="y"))
    return mmm.model


def marginal_roas_draws(posterior, model):
    """Long-run marginal ROAS of each draw, in original units.

    The slope of beta (1 - e^{-lam u}) / (1 + e^{-lam u}) at the mean scaled
    spend u, times the target scale over the channel scale.
    """
    channel_scale = float(np.asarray(model["channel_scale"].get_value()).ravel()[0])
    target_scale = float(model["target_scale"].get_value())
    u = float(np.mean(model["channel_data"].get_value())) / channel_scale
    lam = posterior["saturation_lam"].values.reshape(-1)
    beta = posterior["saturation_beta"].values.reshape(-1)
    e = np.exp(-lam * u)
    return target_scale / channel_scale * beta * 2 * lam * e / (1 + e) ** 2


def main(config_path, out_dir, shard, n_shards):
    cfg = load_config(config_path)
    design = load_config(ROOT / cfg["design_config"])
    spend = calendars(cfg, design, ROOT)
    s = cfg["pymc_marketing"]["sampler"]
    logging.getLogger("pymc").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning)
    models = {}
    rows = []
    with Timer() as timer:
        for index, (cal, alpha, ratio, rep) in enumerate(tasks(cfg)):
            if index % n_shards != shard:
                continue
            if cal not in models:
                models[cal] = build_model(spend[cal], cfg)
            model = models[cal]
            x, y, g_true = task_data(cfg, index, spend)
            with model:
                # The default pipeline: divide the target by its maximum.
                pm.set_data({"target_data": y, "target_scale": float(np.max(y))})
                start = time.perf_counter()
                idata = pm.sample(
                    draws=s["draws"],
                    tune=s["tune"],
                    chains=s["chains"],
                    cores=1,
                    target_accept=s["target_accept"],
                    random_seed=cfg["seed"] + index,
                    progressbar=False,
                    compute_convergence_checks=False,
                )
                seconds = time.perf_counter() - start
            rhat = az.rhat(idata, var_names=PARAMETERS)
            ess = az.ess(idata, var_names=PARAMETERS)
            rows.append(
                {
                    "task": index,
                    "library": "PyMC-Marketing",
                    "calendar": cal,
                    "alpha": alpha,
                    "ratio": ratio,
                    "rep": rep,
                    "g_true": g_true,
                    **posterior_summary(marginal_roas_draws(idata.posterior, model)),
                    "divergences": int(idata.sample_stats["diverging"].values.sum()),
                    "max_rhat": float(max(np.max(rhat[v].values) for v in PARAMETERS)),
                    "min_ess": float(min(np.min(ess[v].values) for v in PARAMETERS)),
                    "seconds": seconds,
                }
            )
            print(index, cal, alpha, ratio, rep, round(seconds, 1), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / f"shard_{shard:02d}.csv", index=False)
    write_meta(
        out_dir / f"shard_{shard:02d}.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
        extra={"shard": shard, "n_shards": n_shards, "library": "PyMC-Marketing"},
    )
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/coverage.yaml")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/coverage_pymc_marketing/shards"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()
    main(args.config, args.out, args.shard, args.n_shards)
