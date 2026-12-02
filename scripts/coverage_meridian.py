"""Coverage study, Meridian: its national model on reference-model data.

Default priors (ROI parametrisation), the same trend and Fourier controls as
the data, and the KPI standardised by Meridian itself, as a user would fit
it. The long-run marginal ROAS is read from each posterior draw: Meridian's
adstock is normalised, so a permanent change of spend moves the adstocked
media by the same amount, and the marginal ROAS is the slope of the Hill curve
at the mean scaled media, converted to KPI and spend units. Runs in the
meridian environment, split into shards; JAX caches are cleared after every
fit to keep memory flat.

    python scripts/coverage_meridian.py --shard 0 --n-shards 1
"""

import argparse
import gc
import logging
import time
import warnings
from pathlib import Path

import arviz as az
import jax
import numpy as np
import pandas as pd
from meridian.data import data_frame_input_data_builder
from meridian.model import model, spec

from mmm_design.coverage import calendars, nuisance, posterior_summary, task_data, tasks
from mmm_design.meta import Timer, load_config, write_meta

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = ["roi_m", "alpha_m", "ec_m", "sigma"]


def build(x, y, cfg):
    n = len(x)
    controls = nuisance(cfg)[:, 1:]
    names = [f"control_{j}" for j in range(controls.shape[1])]
    frame = pd.DataFrame(controls, columns=names)
    frame["time"] = pd.date_range("2024-01-07", periods=n, freq="W-SUN").strftime(
        "%Y-%m-%d"
    )
    frame["kpi"] = y
    frame["spend"] = x
    frame["impressions"] = x * cfg["meridian"]["impressions_per_spend"]
    builder = data_frame_input_data_builder.DataFrameInputDataBuilder(
        kpi_type="revenue", default_kpi_column="kpi"
    )
    data = (
        builder.with_kpi(frame)
        .with_controls(frame, control_cols=names)
        .with_media(
            frame,
            media_cols=["impressions"],
            media_spend_cols=["spend"],
            media_channels=["channel"],
        )
        .build()
    )
    return model.Meridian(input_data=data, model_spec=spec.ModelSpec())


def marginal_roas_draws(mmm, x):
    """sd_kpi * beta * Hill'(m) * m / x_bar at the mean scaled media m."""
    post = mmm.inference_data.posterior
    beta = np.asarray(post["beta_gm"].values).reshape(-1)
    ec = np.asarray(post["ec_m"].values).reshape(-1)
    slope = np.asarray(post["slope_m"].values).reshape(-1)
    media = np.asarray(mmm._model_context.media_tensors.media_scaled)  # noqa: SLF001
    m = float(media.mean())
    sd = float(mmm.kpi_transformer.population_scaled_stdev)
    hill_slope = slope * m ** (slope - 1) * ec**slope / (m**slope + ec**slope) ** 2
    return sd * beta * hill_slope * m / float(np.mean(x))


def main(config_path, out_dir, shard, n_shards):
    cfg = load_config(config_path)
    design = load_config(ROOT / cfg["design_config"])
    spend = calendars(cfg, design, ROOT)
    s = cfg["meridian"]["sampler"]
    logging.getLogger("absl").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    rows = []
    with Timer() as timer:
        for index, (cal, alpha, ratio, rep) in enumerate(tasks(cfg)):
            if index % n_shards != shard:
                continue
            x, y, g_true = task_data(cfg, index, spend)
            mmm = build(x, y, cfg)
            start = time.perf_counter()
            mmm.sample_posterior(
                n_chains=s["n_chains"],
                n_adapt=s["n_adapt"],
                n_burnin=s["n_burnin"],
                n_keep=s["n_keep"],
                seed=cfg["seed"] + index,
            )
            seconds = time.perf_counter() - start
            idata = mmm.inference_data
            rhat = az.rhat(idata, var_names=PARAMETERS)
            ess = az.ess(idata, var_names=PARAMETERS)
            rows.append(
                {
                    "task": index,
                    "library": "Meridian",
                    "calendar": cal,
                    "alpha": alpha,
                    "ratio": ratio,
                    "rep": rep,
                    "g_true": g_true,
                    **posterior_summary(marginal_roas_draws(mmm, x)),
                    "divergences": int(
                        np.asarray(idata.sample_stats["diverging"].values).sum()
                    ),
                    "max_rhat": float(max(np.max(rhat[v].values) for v in PARAMETERS)),
                    "min_ess": float(min(np.min(ess[v].values) for v in PARAMETERS)),
                    "seconds": seconds,
                }
            )
            print(index, cal, alpha, ratio, rep, round(seconds, 1), flush=True)
            # Each fit compiles a new sampler; without this memory keeps growing.
            del mmm, idata
            jax.clear_caches()
            gc.collect()
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / f"shard_{shard:02d}.csv", index=False)
    write_meta(
        out_dir / f"shard_{shard:02d}.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
        extra={"shard": shard, "n_shards": n_shards, "library": "Meridian"},
    )
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/coverage.yaml")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/coverage_meridian/shards"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()
    main(args.config, args.out, args.shard, args.n_shards)
