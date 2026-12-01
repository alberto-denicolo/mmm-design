"""Simulation-based calibration checking of Meridian's national model.

Meridian standardises the KPI with its own sample mean and standard deviation
before fitting, so a KPI simulated from the model and passed in as data would
be rescaled and no longer match the parameters it came from. Here the model
is built once per calendar with a fixed KPI transformer; each replication
draws parameters and a scaled KPI from Meridian's own joint distribution
(the one its sampler conditions on), puts that KPI in place of the
transformed data and runs Meridian's NUTS. With ``rescale_kpi: true`` the
simulated KPI is instead mapped back to original units and passed to a new
Meridian model as data, which then standardises it itself: this is the
default pipeline, and it shows what the standardisation does to calibration.
Ranks of the prior draw among
thinned posterior draws are recorded for every scalar parameter that enters
the likelihood and for the log-likelihood of the data, with sampler
diagnostics. Tasks are split across shards; each has its own seed.

    python scripts/sbc_meridian.py --shard 0 --n-shards 1
"""

import argparse
import gc
import logging
import time
import warnings
from itertools import product
from pathlib import Path

import arviz as az
import jax
import numpy as np
import pandas as pd
from meridian.data import data_frame_input_data_builder
from meridian.model import model, spec

from mmm_design.calendars import load_design_calendars
from mmm_design.meta import Timer, load_config, write_meta
from mmm_design.sbc import rank_statistic, thin

ROOT = Path(__file__).resolve().parents[1]

# Free parameters that enter the likelihood of a national model. The
# geo-level deviations (beta_gm_dev, gamma_gc_dev) are multiplied by zero
# scales in a national model and are left out.
PARAMETERS = ["roi_m", "alpha_m", "ec_m", "sigma", "knot_values", "gamma_c"]
CONTROLS = ["trend", "sin1", "cos1", "sin2", "cos2"]


def build(x, cfg, kpi=None):
    """Meridian on one calendar; returns the model, its sampler and joint law.

    Without ``kpi``, a placeholder KPI with exactly the configured mean and sd
    is used: it only sets the KPI transformer.
    """
    d = cfg["data"]
    n = len(x)
    t = np.arange(n)
    spend = d["spend_mean"] * x / x.mean()
    if kpi is None:
        z = np.random.default_rng(0).normal(size=n)
        kpi = d["kpi_mean"] + d["kpi_sd"] * (z - z.mean()) / z.std()
    frame = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-07", periods=n, freq="W-SUN").strftime(
                "%Y-%m-%d"
            ),
            "kpi": kpi,
            "spend": spend,
            "impressions": spend * d["impressions_per_spend"],
            "trend": t / (n - 1),
            "sin1": np.sin(2 * np.pi * t / 52),
            "cos1": np.cos(2 * np.pi * t / 52),
            "sin2": np.sin(4 * np.pi * t / 52),
            "cos2": np.cos(4 * np.pi * t / 52),
        }
    )
    builder = data_frame_input_data_builder.DataFrameInputDataBuilder(
        kpi_type="revenue", default_kpi_column="kpi"
    )
    data = (
        builder.with_kpi(frame)
        .with_controls(frame, control_cols=CONTROLS)
        .with_media(
            frame,
            media_cols=["impressions"],
            media_spend_cols=["spend"],
            media_channels=["channel"],
        )
        .build()
    )
    mmm = model.Meridian(input_data=data, model_spec=spec.ModelSpec())
    sampler = mmm.posterior_sampler_callable
    joint = sampler._get_joint_dist_unpinned()  # noqa: SLF001

    @jax.jit
    def log_lik(values, y):
        dists, _ = joint.sample_distributions(seed=jax.random.PRNGKey(0), **values)
        return dists._asdict()["y"].log_prob(y).sum()

    return mmm, sampler, joint, jax.jit(jax.vmap(log_lik, in_axes=(0, None)))


def transformer_constants(mmm):
    """Mean and sd that Meridian's KPI transformer uses (population is 1)."""
    t = mmm.kpi_transformer
    return float(t.population_scaled_mean), float(t.population_scaled_stdev)


def to_original_units(values, labels, shift, scale):
    out = values.copy()
    for j, name in enumerate(labels):
        if name == "sigma" or name.startswith("gamma_c"):
            out[:, j] = values[:, j] * scale
        elif name == "knot_values":
            out[:, j] = values[:, j] * scale + shift
    return out


def flatten(values):
    """(draws, k) array and labels from a dict of (draws, ...) arrays."""
    columns, labels = [], []
    for name in PARAMETERS:
        v = np.asarray(values[name]).reshape(len(values[name]), -1)
        for j in range(v.shape[1]):
            columns.append(v[:, j])
            labels.append(name if v.shape[1] == 1 else f"{name}_{j}")
    return np.column_stack(columns), labels


def run_task(mmm, sampler, joint, log_lik, seed, cfg, rng, x):
    s = cfg["sampler"]
    draw = joint.sample(seed=jax.random.PRNGKey(seed))._asdict()
    y = draw["y"]
    # Meridian's standardisation would map the simulated KPI to mean 0 and
    # sd 1; how far it is from that measures what the default pipeline changes.
    y_mean, y_sd = float(np.mean(y)), float(np.std(y))
    y_true, log_lik_true = y, log_lik
    shift_true, scale_true = transformer_constants(mmm)
    if cfg.get("rescale_kpi", False):
        # The default pipeline: the KPI in original units goes in as data and
        # the new model standardises it with its own mean and sd.
        d = cfg["data"]
        kpi = d["kpi_mean"] + d["kpi_sd"] * np.asarray(y).reshape(-1)
        if np.any(kpi < 0):
            raise ValueError("negative KPI in original units: lower data.kpi_sd")
        mmm, sampler, _, log_lik = build(x, cfg, kpi=kpi)
        y = mmm._model_context.kpi_scaled  # noqa: SLF001
    else:
        # Fit to the simulated scaled KPI: replace the cached transformed data
        # and drop the sampler's pinned distributions so they are rebuilt.
        context = mmm._model_context  # noqa: SLF001
        context.__dict__["kpi_scaled"] = y
        sampler._joint_dist = None  # noqa: SLF001
        sampler._joint_dist_sampling = None  # noqa: SLF001
        for group in ("posterior", "sample_stats", "trace"):
            if group in mmm.inference_data.groups():
                delattr(mmm.inference_data, group)
    start = time.perf_counter()
    mmm.sample_posterior(
        n_chains=s["n_chains"],
        n_adapt=s["n_adapt"],
        n_burnin=s["n_burnin"],
        n_keep=s["n_keep"],
        seed=seed + 1,
    )
    seconds = time.perf_counter() - start
    posterior = mmm.inference_data.posterior
    post = {
        name: np.asarray(posterior[name].values).reshape(-1, *posterior[name].shape[2:])
        for name in PARAMETERS
    }
    truth = {name: np.asarray(draw[name])[None, ...] for name in PARAMETERS}
    keep = thin(np.arange(len(post["sigma"])), cfg["thinned_draws"])
    post_kept = {name: v[keep] for name, v in post.items()}
    true_values, labels = flatten(truth)
    post_values, _ = flatten(post_kept)
    # Compare in original KPI units, so that a rescaled fit is judged on what
    # a user reads and not on a change of units: sigma and the control
    # coefficients scale with the KPI sd, the knot value (the baseline) also
    # shifts by its mean; ROI, adstock and Hill parameters have no KPI units.
    shift_fit, scale_fit = transformer_constants(mmm)
    true_values = to_original_units(true_values, labels, shift_true, scale_true)
    post_values = to_original_units(post_values, labels, shift_fit, scale_fit)
    n_obs = np.asarray(y).size
    ll_true = float(np.asarray(log_lik_true(truth, y_true))[0])
    ll_true -= n_obs * np.log(scale_true)
    ll_post = np.asarray(log_lik(post_kept, y)) - n_obs * np.log(scale_fit)
    names = [*labels, "log_lik"]
    true_all = np.append(true_values[0], ll_true)
    post_all = np.column_stack([post_values, ll_post])
    row = {
        f"rank_{name}": rank_statistic(true_all[i], post_all[:, i], rng)
        for i, name in enumerate(names)
    }
    idata = mmm.inference_data
    rhat = az.rhat(idata, var_names=PARAMETERS)
    ess = az.ess(idata, var_names=PARAMETERS)
    roi = post["roi_m"].reshape(-1)
    row.update(
        g_true=float(true_values[0, labels.index("roi_m")]),
        g_post_mean=float(roi.mean()),
        g_post_sd=float(roi.std()),
        log_post_rel_var=float(np.log(roi.var() / roi.mean() ** 2)),
        kpi_sd_fit=scale_fit,
        kpi_scaled_mean=y_mean,
        kpi_scaled_sd=y_sd,
        divergences=int(np.asarray(idata.sample_stats["diverging"].values).sum()),
        max_rhat=float(max(np.max(rhat[v].values) for v in PARAMETERS)),
        min_ess=float(min(np.min(ess[v].values) for v in PARAMETERS)),
        seconds=seconds,
    )
    return row


def main(config_path, out_dir, shard, n_shards):
    cfg = load_config(config_path)
    design = load_config(ROOT / cfg["design_config"])
    calendars = load_design_calendars(design, ROOT, cfg["extra_calendars_from"])
    missing = [c for c in cfg["calendars"] if c not in calendars]
    if missing:
        raise SystemExit(f"calendars not found: {missing}")
    logging.getLogger("absl").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    tasks = list(product(cfg["calendars"], range(cfg["replications"])))
    built = {}
    rows = []
    with Timer() as timer:
        for index, (cal, rep) in enumerate(tasks):
            if index % n_shards != shard:
                continue
            if cal not in built:
                built[cal] = build(calendars[cal], cfg)
            rng = np.random.default_rng([cfg["seed"], index])
            seed = int(np.random.default_rng([cfg["seed"], index, 1]).integers(2**31))
            row = run_task(*built[cal], seed, cfg, rng, calendars[cal])
            # Each fit compiles a new sampler; without this, memory grows by
            # about 70 MB per fit and a shard runs out of memory.
            jax.clear_caches()
            gc.collect()
            rows.append(
                {"task": index, "prior": "default", "calendar": cal, "rep": rep, **row}
            )
            print(index, cal, rep, round(row["seconds"], 1), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / f"shard_{shard:02d}.csv", index=False)
    write_meta(
        out_dir / f"shard_{shard:02d}.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
        extra={"shard": shard, "n_shards": n_shards, "max_rank": cfg["thinned_draws"]},
    )
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/sbc_meridian.yaml"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/sbc_meridian/shards"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()
    main(args.config, args.out, args.shard, args.n_shards)
