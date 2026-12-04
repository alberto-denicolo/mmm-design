"""How many regions should a heavy-up experiment use? Theory against the model.

Identical regions, a fixed budget of extra weekly spend split equally over k
regions for a few weeks. For each between-region sd tau of the log effects,
the Laplace posterior variance of the log marginal ROAS of a typical region
is averaged over the prior (shared parameters and region effects) for every
k, in the hierarchical Hill model of ``mmm_design.geo_model``; the conjugate
Gaussian theory of ``mmm_design.geo`` predicts the best k from
kappa = tau * budget / sqrt(v), with v read off the Fisher information of one
region at small amplitude.

    python scripts/geo_design_check.py
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mmm_design.bayes import Prior  # noqa: E402
from mmm_design.geo import optimal_region_count  # noqa: E402
from mmm_design.geo_model import log_posterior_variances, region_information  # noqa: E402
from mmm_design.identifiability import nuisance_basis  # noqa: E402
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"


def make_prior(p):
    """Prior of the shared parameters from the config."""
    return Prior.from_moments(
        p["alpha"]["mean"],
        p["alpha"]["sd"],
        (p["shape"]["median"], p["shape"]["log_sd"]),
        (p["ratio"]["median"], p["ratio"]["log_sd"]),
        (p["contribution"]["median"], p["contribution"]["log_sd"]),
    )


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    n, t = cfg["n_regions"], cfg["n_weeks"]
    q = jnp.asarray(
        nuisance_basis(t, None, cfg["nuisance"]["trend"], cfg["nuisance"]["n_fourier"])
    )
    window = jnp.zeros(t).at[cfg["window"][0] : cfg["window"][1]].set(1.0)
    sizes = jnp.ones(n)
    sigmas = jnp.full(n, cfg["noise_sd"])
    key = jax.random.PRNGKey(cfg["seed"])
    k_phi, k_z, k_noise = jax.random.split(key, 3)
    zs = jax.random.normal(k_z, (cfg["draws"], n))
    noise_keys = jax.random.split(k_noise, cfg["draws"])

    def make_criterion(prior):
        thetas = jnp.concatenate([prior.sample_phi(k_phi, cfg["draws"]), zs], axis=1)

        @jax.jit
        def criterion(spend, tau):
            return jax.vmap(
                lambda th, k: log_posterior_variances(
                    th, k, spend, cfg["x_bar"], sizes, tau, q, sigmas, prior
                )
            )(thetas, noise_keys)

        return criterion

    phi_centre = jnp.log(
        jnp.array(
            [
                1.0,
                cfg["priors"]["known"]["shape"]["median"],
                cfg["priors"]["known"]["ratio"]["median"],
                cfg["priors"]["known"]["contribution"]["median"],
            ]
        )
    )  # logit(0.5) = 0 = log(1)
    criteria = {
        name: make_criterion(make_prior(p)) for name, p in cfg["priors"].items()
    }
    prior_var = cfg["priors"]["known"]["contribution"]["log_sd"] ** 2
    region = {
        "x_bar": cfg["x_bar"],
        "size": 1.0,
        "phi": phi_centre,
        "window": window,
        "n_weeks": t,
        "q": q,
        "sigma": cfg["noise_sd"],
    }
    rows = []
    with Timer() as timer:
        for tau in cfg["taus"]:
            small = 0.05
            v = float(small**2 * tau**2 / region_information(small, tau=tau, **region))
            kappa = tau * cfg["budget"] / np.sqrt(v)
            k_star = optimal_region_count(kappa, n)
            for k in cfg["region_counts"]:
                delta = cfg["budget"] / k
                spend = jnp.full((n, t), cfg["x_bar"]).at[:k].add(delta * window)
                # conjugate theory: information v / delta^2 per region, and the
                # information of one region at this amplitude in the Hill model
                h = k * delta**2 / (tau**2 * delta**2 + v)
                info = float(region_information(delta, tau=tau, **region))
                h_nl = k / (tau**2 + tau**2 / info)
                row = {
                    "tau": tau,
                    "v": v,
                    "kappa": kappa,
                    "k_theory": k_star,
                    "regions": k,
                    "amplitude": delta,
                    "theory_log_var": float(np.log(1 / (1 / prior_var + h))),
                    "theory_nl_log_var": float(np.log(1 / (1 / prior_var + h_nl))),
                }
                for name, criterion in criteria.items():
                    vals = np.asarray(criterion(spend, jnp.asarray(tau)))
                    row[f"level_{name}"] = float(np.mean(vals[:, 0]))
                    row[f"roas_{name}"] = float(np.mean(vals[:, 1]))
                    row[f"roas_{name}_se"] = float(
                        np.std(vals[:, 1]) / np.sqrt(len(vals))
                    )
                rows.append(row)
                print(f"tau {tau}: k {k:2d}", flush=True)
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "geo_design_check.csv", index=False)
    plot(table, fig_dir)
    write_numbers(table, fig_dir)
    write_meta(
        out_dir / "geo_design_check.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    print((fig_dir / "geo_design_numbers.tex").read_text())
    print(f"run time: {timer.seconds:.0f} s")


def plot(table, fig_dir):
    panels = [
        ("level_known", "effect level, shape known"),
        ("level_uncertain", "effect level, shape uncertain"),
        ("roas_uncertain", "marginal ROAS, shape uncertain"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    for i, (tau, sub) in enumerate(table.groupby("tau")):
        style = {"color": SERIES[i], "marker": MARKERS[i], "ms": 3.2, "lw": 1.2}
        for ax, (col, _) in zip(axes, panels, strict=True):
            rel = np.exp(0.5 * (sub[col] - sub[col].min()))
            ax.plot(sub.regions, rel, label=rf"$\tau = {tau:g}$", **style)
        theory = np.exp(0.5 * (sub.theory_nl_log_var - sub.theory_nl_log_var.min()))
        axes[0].plot(sub.regions, theory, color=SERIES[i], lw=0.9, ls="--")
    for ax, (_, title) in zip(axes, panels, strict=True):
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20])
        ax.set_xticklabels(["1", "2", "5", "10", "20"])
        ax.set_xlabel("regions with extra spend", fontsize=7.5, color=INK)
        ax.set_ylim(0.95, 2.0)
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK)
    axes[0].set_ylabel("posterior sd / smallest", fontsize=8, color=INK)
    axes[2].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "geo_design_check.pdf")
    plt.close(fig)


def write_numbers(table, fig_dir):
    lines = ["% Generated by scripts/geo_design_check.py; do not edit by hand."]
    for tag, (tau, sub) in zip("ABCD", table.groupby("tau"), strict=False):
        k_theory = int(sub.k_theory.iloc[0])

        def argmin(col, sub=sub):
            return int(sub.loc[sub[col].idxmin(), "regions"])

        def loss_at(k, col, sub=sub):
            # posterior sd at k regions over the smallest, minus one, in per cent
            at = sub[sub.regions == k]
            if not len(at):
                return "--"
            ratio = np.exp(0.5 * (float(at[col].iloc[0]) - sub[col].min()))
            return f"{100 * (ratio - 1):.0f}"

        gap = np.abs(sub.level_known - sub.theory_nl_log_var).max()
        values = {
            "Tau": f"{tau:g}",
            "Kappa": f"{float(sub.kappa.iloc[0]):.1f}",
            "KTheory": str(k_theory),
            "KTheoryNl": str(argmin("theory_nl_log_var")),
            "KKnown": str(argmin("level_known")),
            "KLevel": str(argmin("level_uncertain")),
            "KRoas": str(argmin("roas_uncertain")),
            "RoasLoss": loss_at(k_theory, "roas_uncertain"),
            "KnownGap": f"{100 * (np.exp(0.5 * gap) - 1):.0f}",
        }
        for name, value in values.items():
            lines.append(rf"\newcommand{{\Geo{name}{tag}}}{{{value}}}")
    (fig_dir / "geo_design_numbers.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/geo_design_check.yaml"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/geo_design_check")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
