"""Fit y_t = mu + theta * A_t(alpha) + eps_t with NumPyro on simulated data.

Checks that the NumPyro/JAX environment installs and samples, and that the JAX
adstock agrees with the NumPy reference in mmm_design.transforms. Writes a
summary CSV and a .meta.json to results/smoke/.

    python scripts/env_smoke/numpyro_adstock.py
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS

from mmm_design.meta import Timer, load_config, write_meta
from mmm_design.transforms import geometric_adstock

ROOT = Path(__file__).resolve().parents[2]


def adstock_scan(x, alpha):
    def step(carry, x_t):
        carry = alpha * carry + x_t
        return carry, carry

    _, adstock = jax.lax.scan(step, 0.0, x)
    return adstock


def model(x, y=None):
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    theta = numpyro.sample("theta", dist.HalfNormal(5.0))
    alpha = numpyro.sample("alpha", dist.Beta(2.0, 2.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    mean = mu + theta * adstock_scan(x, alpha)
    numpyro.sample("y", dist.Normal(mean, sigma), obs=y)


def simulate(rng, n_weeks, alpha, theta, noise_sd):
    # AR(1) log-spend so that the calendar has some low-frequency variation.
    log_x = np.zeros(n_weeks)
    for t in range(1, n_weeks):
        log_x[t] = 0.7 * log_x[t - 1] + 0.5 * rng.standard_normal()
    x = np.exp(log_x)
    y = (
        1.0
        + theta * geometric_adstock(x, alpha)
        + noise_sd * rng.standard_normal(n_weeks)
    )
    return x, y


def main(config_path, out_dir):
    config = load_config(config_path)
    seed = config["seed"]
    settings = config["numpyro"]
    numpyro.set_host_device_count(settings["chains"])

    rng = np.random.default_rng(seed)
    x, y = simulate(
        rng,
        settings["n_weeks"],
        settings["true_alpha"],
        settings["true_theta"],
        settings["noise_sd"],
    )
    max_gap = float(
        np.max(
            np.abs(
                adstock_scan(jnp.asarray(x), settings["true_alpha"])
                - geometric_adstock(x, settings["true_alpha"])
            )
        )
    )

    mcmc = MCMC(
        NUTS(model),
        num_warmup=settings["warmup"],
        num_samples=settings["draws"],
        num_chains=settings["chains"],
        chain_method="parallel",
        progress_bar=False,
    )
    with Timer() as timer:
        mcmc.run(jax.random.PRNGKey(seed), x=jnp.asarray(x), y=jnp.asarray(y))
        jax.block_until_ready(mcmc.get_samples())

    samples = mcmc.get_samples(group_by_chain=True)
    rows = []
    for name in ("mu", "theta", "alpha", "sigma"):
        draws = np.asarray(samples[name])
        rows.append(
            {
                "parameter": name,
                "mean": draws.mean(),
                "sd": draws.std(),
                "r_hat": float(numpyro.diagnostics.split_gelman_rubin(draws)),
                "ess": float(numpyro.diagnostics.effective_sample_size(draws)),
            }
        )
    summary = pd.DataFrame(rows).set_index("parameter")
    divergences = int(mcmc.get_extra_fields()["diverging"].sum())

    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "numpyro_adstock.csv")
    write_meta(
        out_dir / "numpyro_adstock.meta.json",
        config=config,
        seed=seed,
        duration_seconds=timer.seconds,
        extra={
            "divergences": divergences,
            "max_abs_gap_jax_vs_numpy_adstock": max_gap,
            "jax_backend": jax.default_backend(),
        },
    )
    print(summary)
    print(f"divergences: {divergences}, adstock gap: {max_gap:.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/env_smoke.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results/smoke")
    args = parser.parse_args()
    main(args.config, args.out)
