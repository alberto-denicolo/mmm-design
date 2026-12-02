"""Coverage study, our model: NUTS on the reference model with a moderate prior.

Fits each data set of the coverage study (see ``mmm_design.coverage``) with
the model it came from, noise sd known, and records posterior summaries of the
long-run marginal ROAS. The prior does not match the true parameters, which
lie on a grid, so coverage need not be nominal even here: this is the
reference against which the libraries are read. Runs in the numpyro
environment, split into shards.

    python scripts/coverage_numpyro.py --shard 0 --n-shards 1
"""

import argparse
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

from mmm_design.coverage import calendars, nuisance, posterior_summary, task_data, tasks
from mmm_design.meta import Timer, load_config, write_meta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bayes_design import make_prior  # noqa: E402
from sbc_numpyro import _targets, make_sampler  # noqa: E402


def main(config_path, out_dir, shard, n_shards):
    cfg = load_config(config_path)
    design = load_config(ROOT / cfg["design_config"])
    spend = calendars(cfg, design, ROOT)
    q = jnp.asarray(np.linalg.qr(nuisance(cfg))[0])
    prior = make_prior(design["priors"][cfg["numpyro"]["prior"]])
    model_cfg = {"x_bar": cfg["x_bar"], "noise_sd": cfg["noise_sd"]}
    sampler = make_sampler(prior, model_cfg, q, cfg["numpyro"]["nuts"])
    rows = []
    with Timer() as timer:
        for index, (cal, alpha, ratio, rep) in enumerate(tasks(cfg)):
            if index % n_shards != shard:
                continue
            x, y, g_true = task_data(cfg, index, spend)
            u = jnp.asarray(y - np.asarray(q) @ (np.asarray(q).T @ y))
            start = time.perf_counter()
            sampler.run(
                jax.random.PRNGKey(cfg["seed"] + index),
                u,
                jnp.asarray(x),
                extra_fields=("diverging",),
            )
            seconds = time.perf_counter() - start
            by_chain = np.asarray(sampler.get_samples(group_by_chain=True)["phi"])
            draws = np.asarray(_targets(jnp.asarray(by_chain.reshape(-1, 4)), x.mean()))
            rows.append(
                {
                    "task": index,
                    "library": "own model",
                    "calendar": cal,
                    "alpha": alpha,
                    "ratio": ratio,
                    "rep": rep,
                    "g_true": g_true,
                    **posterior_summary(draws),
                    "divergences": int(
                        np.asarray(sampler.get_extra_fields()["diverging"]).sum()
                    ),
                    "max_rhat": float(np.max(split_gelman_rubin(by_chain))),
                    "min_ess": float(np.min(effective_sample_size(by_chain))),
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
        extra={"shard": shard, "n_shards": n_shards, "library": "own model"},
    )
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/coverage.yaml")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/coverage_numpyro/shards"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()
    main(args.config, args.out, args.shard, args.n_shards)
