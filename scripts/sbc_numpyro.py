"""Simulation-based calibration checking of NUTS on the one-channel model.

For each prior, calendar and replication: draw parameters from the prior,
simulate residual data, fit by NUTS in NumPyro (default initialisation, not
at the truth), and record the rank of the prior draw among thinned posterior
draws for logit alpha, log s, log r, log c, the marginal ROAS and the
log-likelihood of the data, together with sampler diagnostics. Tasks are
split across shards so that the run fits in several CI jobs; each task has
its own seed, so the results do not depend on the number of shards.

    python scripts/sbc_numpyro.py --shard 0 --n-shards 1
"""

import argparse
import sys
import time
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import MCMC, NUTS

from mmm_design.bayes import log_likelihood, natural_params, simulate, target
from mmm_design.calendars import load_design_calendars
from mmm_design.finite import nuisance_matrix
from mmm_design.hill_model import relative_variance
from mmm_design.meta import Timer, load_config, write_meta
from mmm_design.sbc import rank_statistic, thin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bayes_design import make_prior  # noqa: E402

QUANTITIES = ["logit_alpha", "log_s", "log_r", "log_c", "g_m", "log_lik"]


def all_calendars(cfg, design):
    return load_design_calendars(design, ROOT, cfg["extra_calendars_from"])


def tasks(cfg):
    """Every (prior, calendar, replication), in a fixed order."""
    return list(product(cfg["priors"], cfg["calendars"], range(cfg["replications"])))


def make_sampler(prior, design, q, nuts):
    x_bar, sigma = design["x_bar"], design["noise_sd"]

    def model(y, x):
        phi = numpyro.sample(
            "phi", dist.ImproperUniform(dist.constraints.real_vector, (), (4,))
        )
        numpyro.factor(
            "log_post",
            log_likelihood(phi, y, x, x_bar, q, sigma) + prior.log_density(phi),
        )

    return MCMC(
        NUTS(
            model,
            target_accept_prob=nuts["target_accept"],
            max_tree_depth=nuts["max_tree_depth"],
        ),
        num_warmup=nuts["warmup"],
        num_samples=nuts["samples"],
        num_chains=nuts["chains"],
        chain_method="sequential",
        progress_bar=False,
        jit_model_args=True,
    )


def test_quantities(phi, y, x, x_bar, q, sigma):
    """The test quantities at one parameter value, for fixed data."""
    return jnp.concatenate(
        [
            phi,
            jnp.atleast_1d(target(phi, x_bar)),
            jnp.atleast_1d(log_likelihood(phi, y, x, x_bar, q, sigma)),
        ]
    )


# Compiled once at module level: building fresh closures for every task made
# JAX compile new scans each time, and memory grew by about 10 MB per fit.
@jax.jit
def _simulate(key, phi, x, x_bar, q, sigma):
    return simulate(key, phi, x, x_bar, q, sigma)


@jax.jit
def _quantities(draws, y, x, x_bar, q, sigma):
    return jax.vmap(test_quantities, in_axes=(0, None, None, None, None, None))(
        draws, y, x, x_bar, q, sigma
    )


@jax.jit
def _targets(draws, x_bar):
    return jax.vmap(target, in_axes=(0, None))(draws, x_bar)


@jax.jit
def _log_cr(phi, x, x_bar, q, sigma):
    return jnp.log(relative_variance(x, natural_params(phi, x_bar), x_bar, q, sigma))


def run_task(sampler, key, prior, x, design, q, cfg, rng):
    x_bar, sigma = design["x_bar"], design["noise_sd"]
    k_phi, k_y, k_mcmc = jax.random.split(key, 3)
    phi = prior.sample_phi(k_phi, 1)[0]
    y = _simulate(k_y, phi, x, x_bar, q, sigma)
    start = time.perf_counter()
    sampler.run(k_mcmc, y, x, extra_fields=("diverging", "num_steps"))
    seconds = time.perf_counter() - start
    by_chain = np.asarray(sampler.get_samples(group_by_chain=True)["phi"])
    extra = sampler.get_extra_fields()
    max_steps = 2 ** cfg["nuts"]["max_tree_depth"] - 1
    draws = by_chain.reshape(-1, 4)
    keep = jnp.asarray(thin(draws, cfg["thinned_draws"]))
    post = np.asarray(_quantities(keep, y, x, x_bar, q, sigma))
    truth = np.asarray(_quantities(phi[None, :], y, x, x_bar, q, sigma))[0]
    g_draws = np.asarray(_targets(jnp.asarray(draws), x_bar))
    row = {
        f"rank_{name}": rank_statistic(truth[i], post[:, i], rng)
        for i, name in enumerate(QUANTITIES)
    }
    row.update(
        g_true=float(truth[4]),
        g_post_mean=float(g_draws.mean()),
        g_post_sd=float(g_draws.std()),
        log_post_rel_var=float(np.log(g_draws.var() / g_draws.mean() ** 2)),
        log_cr_rel_var=float(_log_cr(phi, x, x_bar, q, sigma)),
        divergences=int(np.asarray(extra["diverging"]).sum()),
        # share of iterations that hit the tree-depth cap (2^depth - 1 steps)
        depth_saturated=float(np.mean(np.asarray(extra["num_steps"]) >= max_steps)),
        max_rhat=float(np.max(split_gelman_rubin(by_chain))),
        min_ess=float(np.min(effective_sample_size(by_chain))),
        seconds=seconds,
    )
    return row


def main(config_path, out_dir, shard, n_shards):
    cfg = load_config(config_path)
    design = load_config(ROOT / cfg["design_config"])
    calendars = all_calendars(cfg, design)
    missing = [c for c in cfg["calendars"] if c not in calendars]
    if missing:
        raise SystemExit(f"calendars not found: {missing}")
    z = nuisance_matrix(
        design["n_weeks"], design["nuisance"]["trend"], design["nuisance"]["n_fourier"]
    )
    q = jnp.asarray(np.linalg.qr(z)[0])
    priors = {p: make_prior(design["priors"][p]) for p in cfg["priors"]}
    samplers = {p: make_sampler(priors[p], design, q, cfg["nuts"]) for p in priors}
    base = jax.random.PRNGKey(cfg["seed"])
    rows = []
    with Timer() as timer:
        for index, (p, cal, rep) in enumerate(tasks(cfg)):
            if index % n_shards != shard:
                continue
            key = jax.random.fold_in(base, index)
            rng = np.random.default_rng([cfg["seed"], index])
            x = jnp.asarray(calendars[cal])
            row = run_task(samplers[p], key, priors[p], x, design, q, cfg, rng)
            rows.append({"task": index, "prior": p, "calendar": cal, "rep": rep, **row})
            print(index, p, cal, rep, round(row["seconds"], 1), flush=True)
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
        "--config", type=Path, default=ROOT / "configs/sbc_numpyro.yaml"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/sbc_numpyro/shards")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()
    main(args.config, args.out, args.shard, args.n_shards)
