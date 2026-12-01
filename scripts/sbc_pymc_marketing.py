"""Simulation-based calibration checking of PyMC-Marketing's default MMM.

PyMC-Marketing divides the target by a scale computed from the data before
fitting. If simulated data were passed through ``fit``, the scale would be
recomputed from them and the fitted model would no longer be the one the data
came from, so the check would fail whatever the sampler does. Here the model
is built once per calendar with a fixed target scale; each replication draws
parameters and a scaled target from the prior predictive distribution, puts
that target into the model's data container unchanged and samples with
PyMC's NUTS. With ``rescale_target: true`` the target scale is instead
recomputed from each simulated data set, as ``fit`` does by default, which
shows what the default pipeline does to calibration. The ranks of the prior
draw among thinned posterior draws are
recorded for every scalar parameter, the long-run marginal effect of spend at
its mean and the log-likelihood of the data, with sampler diagnostics. Tasks
are split across shards; each has its own seed.

    python scripts/sbc_pymc_marketing.py --shard 0 --n-shards 1
"""

import argparse
import logging
import time
import warnings
from itertools import product
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from scipy import stats

from mmm_design.calendars import load_design_calendars
from mmm_design.meta import Timer, load_config, write_meta
from mmm_design.sbc import rank_statistic, thin

ROOT = Path(__file__).resolve().parents[1]

PARAMETERS = [
    "intercept_contribution",
    "adstock_alpha",
    "saturation_lam",
    "saturation_beta",
    "gamma_control",
    "gamma_fourier",
    "y_sigma",
]


def build_model(x, cfg):
    """The library's default model on one calendar, with the target scale fixed."""
    n = len(x)
    t = np.arange(n)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-07", periods=n, freq="W-SUN"),
            "spend": x,
            "trend": t / (n - 1),
        }
    )
    mmm = MMM(
        date_column="date",
        channel_columns=["spend"],
        control_columns=["trend"],
        adstock=GeometricAdstock(l_max=cfg["model"]["l_max"]),
        saturation=LogisticSaturation(),
        yearly_seasonality=cfg["model"]["yearly_seasonality"],
    )
    # A constant target only sets the target scale, overwritten per task.
    mmm.build_model(frame, pd.Series(np.full(n, cfg["target_scale"]), name="y"))
    return mmm.model


def flatten(group, names):
    """(draws, k) array of every scalar coordinate of the named variables."""
    columns, labels = [], []
    for name in names:
        values = np.asarray(group[name].values)
        values = values.reshape(values.shape[0] * values.shape[1], -1)
        for j in range(values.shape[1]):
            columns.append(values[:, j])
            labels.append(name if values.shape[1] == 1 else f"{name}_{j}")
    return np.column_stack(columns), labels


def marginal_effect(lam, beta, x_mean):
    """d/dx of beta (1 - e^{-lam x}) / (1 + e^{-lam x}) at the mean scaled spend.

    The default geometric adstock is normalised, so a permanent change of spend
    moves the adstock by the same amount: this is the long-run marginal effect
    in scaled units, proportional to the marginal ROAS.
    """
    e = np.exp(-lam * x_mean)
    return beta * 2 * lam * e / (1 + e) ** 2


def log_likelihood(y, mu, sigma):
    return stats.norm.logpdf(y, mu, sigma[:, None]).sum(axis=1)


def run_task(model, seed, cfg, rng):
    s = cfg["sampler"]
    x_mean = float(np.mean(model["channel_data"].get_value()))
    x_mean /= float(np.asarray(model["channel_scale"].get_value()).ravel()[0])
    with model:
        prior = pm.sample_prior_predictive(draws=1, random_seed=seed)
        y = prior.prior_predictive["y"].values.reshape(-1)
        scale = cfg["target_scale"]
        data = {"target_data": y * scale, "target_scale": scale}
        if cfg.get("rescale_target", False):
            # What fit() does by default: divide by the (signed) data maximum.
            data["target_scale"] = float(np.max(y * scale))
        pm.set_data(data)
        start = time.perf_counter()
        idata = pm.sample(
            draws=s["draws"],
            tune=s["tune"],
            chains=s["chains"],
            cores=1,
            target_accept=s["target_accept"],
            random_seed=seed + 1,
            progressbar=False,
            compute_convergence_checks=False,
        )
        seconds = time.perf_counter() - start
    truth, labels = flatten(prior.prior, PARAMETERS)
    post, _ = flatten(idata.posterior, PARAMETERS)
    i_lam, i_beta = labels.index("saturation_lam"), labels.index("saturation_beta")
    i_sigma = labels.index("y_sigma")
    keep = thin(np.arange(post.shape[0]), cfg["thinned_draws"])
    # Everything is compared in original units of the target, so that a
    # rescaled fit is judged on what a user reads, not on a change of units.
    # The prior draw lives on the fixed scale, the posterior on the scale the
    # fit used (the same one unless rescaled). Shape parameters have no units.
    s_true = scale
    s_fit = float(model["target_scale"].get_value())
    units = np.array(
        [0.0 if n.startswith(("adstock", "saturation_lam")) else 1.0 for n in labels]
    )
    n_obs = len(y)
    y_fit = y * s_true / s_fit
    mu_true = prior.prior["mu"].values.reshape(1, -1)
    mu_post = idata.posterior["mu"].values.reshape(post.shape[0], -1)
    truth_all = np.concatenate(
        [
            truth[0] * s_true**units,
            s_true * marginal_effect(truth[:, i_lam], truth[:, i_beta], x_mean),
            log_likelihood(y, mu_true, truth[:, i_sigma]) - n_obs * np.log(abs(s_true)),
        ]
    )
    post_all = np.column_stack(
        [
            post[keep] * s_fit**units,
            s_fit * marginal_effect(post[keep, i_lam], post[keep, i_beta], x_mean),
            log_likelihood(y_fit, mu_post[keep], post[keep, i_sigma])
            - n_obs * np.log(abs(s_fit)),
        ]
    )
    names = [*labels, "g_m", "log_lik"]
    row = {
        f"rank_{name}": rank_statistic(truth_all[i], post_all[:, i], rng)
        for i, name in enumerate(names)
    }
    rhat = az.rhat(idata, var_names=PARAMETERS)
    ess = az.ess(idata, var_names=PARAMETERS)
    g_draws = s_fit * marginal_effect(post[:, i_lam], post[:, i_beta], x_mean)
    row.update(
        g_true=float(truth_all[len(labels)]),
        target_scale_fit=s_fit,
        g_post_mean=float(g_draws.mean()),
        g_post_sd=float(g_draws.std()),
        log_post_rel_var=float(np.log(g_draws.var() / g_draws.mean() ** 2)),
        # What the default data-derived scale would be, relative to the fixed
        # one: 1 means rescaling would leave the data unchanged.
        data_scale_ratio=float(np.max(y)),
        divergences=int(idata.sample_stats["diverging"].values.sum()),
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
    logging.getLogger("pymc").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning)
    tasks = list(product(cfg["calendars"], range(cfg["replications"])))
    models = {}
    rows = []
    with Timer() as timer:
        for index, (cal, rep) in enumerate(tasks):
            if index % n_shards != shard:
                continue
            if cal not in models:
                models[cal] = build_model(calendars[cal], cfg)
            rng = np.random.default_rng([cfg["seed"], index])
            # one integer seed per task, independent of the sharding
            seed = int(np.random.default_rng([cfg["seed"], index, 1]).integers(2**31))
            row = run_task(models[cal], seed, cfg, rng)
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
        "--config", type=Path, default=ROOT / "configs/sbc_pymc_marketing.yaml"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/sbc_pymc_marketing/shards"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()
    main(args.config, args.out, args.shard, args.n_shards)
