"""Pseudo-Bayesian spend calendars for the marginal ROAS.

The criterion is U1(x) = E_prior[ log(Var(g_m) / g_m^2) ], the prior
expectation of the log Cramer-Rao relative variance of the long-run marginal
ROAS in the
one-channel Hill model with (beta, K, s, alpha) unknown and intercept, trend
and Fourier terms profiled out. It is estimated with a fixed set of prior
draws, minimised over calendars with 0 <= spend <= cap x mean and fixed budget
by projected gradient (JAX), optionally with a penalty on the expected revenue
loss, and every calendar is then scored on fresh draws from every prior.

    python scripts/pseudo_bayes_design.py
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

from mmm_design.finite import nuisance_matrix  # noqa: E402
from mmm_design.hill_model import (  # noqa: E402
    parameters_from_operating_point,
    relative_variance,
    revenue_loss,
)
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"


def draw_prior(spec, n, rng, cfg):
    """Parameter draws (n, 4) from one prior specification."""
    m, sd = spec["alpha"]["mean"], spec["alpha"]["sd"]
    k = m * (1 - m) / sd**2 - 1
    alpha = np.clip(rng.beta(m * k, (1 - m) * k, n), 0.02, 0.95)
    shape = spec["shape"]["median"] * np.exp(
        spec["shape"]["log_sd"] * rng.normal(size=n)
    )
    ratio = spec["ratio"]["median"] * np.exp(
        spec["ratio"]["log_sd"] * rng.normal(size=n)
    )
    return parameters_from_operating_point(
        jnp.asarray(alpha),
        jnp.asarray(shape),
        jnp.asarray(ratio),
        cfg["x_bar"],
        cfg["revenue_per_week"],
    )


def prior_point(spec, cfg):
    """The prior's centre: mean carryover, median shape and operating point."""
    return parameters_from_operating_point(
        jnp.asarray(spec["alpha"]["mean"]),
        jnp.asarray(spec["shape"]["median"]),
        jnp.asarray(spec["ratio"]["median"]),
        cfg["x_bar"],
        cfg["revenue_per_week"],
    )[None, :]


class Criterion:
    def __init__(self, cfg, q):
        x_bar, tail, rev, sigma = (
            cfg["x_bar"],
            cfg["tail_weeks"],
            cfg["revenue_per_week"],
            cfg["noise_sd"],
        )

        def rel_var(x, draws):
            return jax.vmap(lambda p: relative_variance(x, p, x_bar, q, sigma))(draws)

        def loss(x, draws):
            return jax.vmap(lambda p: revenue_loss(x, p, x_bar, tail, rev))(draws)

        def objective(x, draws, penalty):
            # mean of logs, not log of mean: the plain mean is dominated by the
            # few draws where the marginal ROAS is close to zero
            log_rv = jnp.mean(jnp.log(rel_var(x, draws)))
            return log_rv + penalty * jnp.mean(loss(x, draws))

        self.rel_var = jax.jit(rel_var)
        self.loss = jax.jit(loss)
        self.value_and_grad = jax.jit(jax.value_and_grad(objective))


def project(x, x_bar, cap):
    lo, hi = -x.max(), cap - x.min()
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if np.clip(x + mid, 0.0, cap).mean() > x_bar:
            hi = mid
        else:
            lo = mid
    return np.clip(x + 0.5 * (lo + hi), 0.0, cap)


def optimise(crit, draws, penalty, cfg, rng):
    x_bar, cap = cfg["x_bar"], cfg["spend_cap"] * cfg["x_bar"]
    best_f, best_x = np.inf, None
    for _ in range(cfg["restarts"]):
        x = project(x_bar * (1 + 0.5 * rng.normal(size=cfg["n_weeks"])), x_bar, cap)
        f, g = crit.value_and_grad(jnp.asarray(x), draws, penalty)
        f, step = float(f), 0.05 * x_bar
        for _ in range(cfg["iterations"]):
            g = np.asarray(g)
            scale = np.abs(g).max()
            if not np.isfinite(scale) or scale == 0:
                break
            for _ in range(25):
                cand = project(x - step * g / scale, x_bar, cap)
                fc, gc = crit.value_and_grad(jnp.asarray(cand), draws, penalty)
                if float(fc) < f:
                    x, f, g, step = cand, float(fc), gc, step * 1.2
                    break
                step *= 0.5
            else:
                break
        if f < best_f:
            best_f, best_x = f, x
    return best_x


def reference_calendars(cfg, rng):
    n, x_bar = cfg["n_weeks"], cfg["x_bar"]
    t = np.arange(n)
    slow = np.cos(2 * np.pi * t / 93)
    slow = (slow - slow.mean()) / np.abs(slow - slow.mean()).max()
    log_x = np.zeros(n)
    for i in range(1, n):
        log_x[i] = 0.7 * log_x[i - 1] + rng.normal()
    hist = np.exp(0.3 * log_x)
    cap = cfg["spend_cap"] * x_bar
    return {
        "slow sinusoid": project(x_bar * (1 + slow), x_bar, cap),
        "historical AR(1)": project(x_bar * hist / hist.mean(), x_bar, cap),
    }


def plot(calendars, cfg, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = [
        k for k in calendars if k.startswith("pseudo-Bayes") and k.endswith("penalty 0")
    ]
    names = ["local, prior centre, penalty 0", *names]
    fig, axes = plt.subplots(len(names), 1, figsize=(7, 1.45 * len(names)), sharex=True)
    for ax, name in zip(axes, names, strict=True):
        x = calendars[name] / cfg["x_bar"]
        ax.step(np.arange(len(x)), x, where="mid", color=SERIES[0], lw=1.2)
        ax.set_title(name, fontsize=8, color=INK)
        ax.set_ylim(-0.1, cfg["spend_cap"] + 0.2)
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK)
    axes[-1].set_xlabel("week (spend in units of its mean)", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(fig_dir / "pseudo_bayes_calendars.pdf")
    plt.close(fig)


def write_priors_tex(priors, fig_dir):
    """Table of the prior specifications, from the config."""
    lines = [
        "% Generated by scripts/pseudo_bayes_design.py; do not edit by hand.",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"prior & \multicolumn{2}{c}{$\alpha$ (Beta)}"
        r" & \multicolumn{2}{c}{$s$ (log-normal)}"
        r" & \multicolumn{2}{c}{$\bar A/K$ (log-normal)} \\",
        r" & mean & sd & median & log-sd & median & log-sd \\",
        r"\midrule",
    ]
    for name, p in priors.items():
        a, s_, r = p["alpha"], p["shape"], p["ratio"]
        lines.append(
            f"{name} & {a['mean']:g} & {a['sd']:g}"
            f" & {s_['median']:g} & {s_['log_sd']:g}"
            f" & {r['median']:g} & {r['log_sd']:g} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (fig_dir / "pseudo_bayes_priors.tex").write_text("\n".join(lines), encoding="utf-8")


def write_tex(table, prior_names, fig_dir):
    cols = "l" + "r" * (2 * len(prior_names))
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{p}}}" for p in prior_names)
    sub = " & ".join(["rel.\\ sd & loss \\%"] * len(prior_names))
    lines = [
        "% Generated by scripts/pseudo_bayes_design.py; do not edit by hand.",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        rf"calendar & {head} \\",
        rf" & {sub} \\",
        r"\midrule",
    ]
    for name, sub_df in table.groupby("calendar", sort=False):
        cells = []
        for p in prior_names:
            r = sub_df[sub_df.prior == p].iloc[0]
            cells += [f"{r.geo_mean_rel_sd:.3f}", f"{100 * r.mean_loss:.1f}"]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (fig_dir / "pseudo_bayes_table.tex").write_text("\n".join(lines), encoding="utf-8")

    def cell(cal, prior, col):
        r = table[(table.calendar == cal) & (table.prior == prior)]
        return float(r[col].iloc[0])

    local = "local, prior centre, penalty 0"
    vague = "pseudo-Bayes, vague, penalty 0"
    gain_geo = 1 - cell(vague, "vague", "geo_mean_rel_sd") / cell(
        local, "vague", "geo_mean_rel_sd"
    )
    gain_p90 = 1 - cell(vague, "vague", "p90_rel_sd") / cell(
        local, "vague", "p90_rel_sd"
    )
    worse_tight = (
        cell(vague, "tight", "geo_mean_rel_sd")
        / cell(local, "tight", "geo_mean_rel_sd")
        - 1
    )
    macros = [
        "% Generated by scripts/pseudo_bayes_design.py; do not edit by hand.",
        rf"\newcommand{{\PbGainGeoVague}}{{{100 * gain_geo:.0f}}}",
        rf"\newcommand{{\PbGainTailVague}}{{{100 * gain_p90:.0f}}}",
        rf"\newcommand{{\PbWorseGeoTight}}{{{100 * worse_tight:.0f}}}",
        "",
    ]
    (fig_dir / "pseudo_bayes_numbers.tex").write_text(
        "\n".join(macros), encoding="utf-8"
    )


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["seed"])
    z = nuisance_matrix(
        cfg["n_weeks"], cfg["nuisance"]["trend"], cfg["nuisance"]["n_fourier"]
    )
    q = jnp.asarray(np.linalg.qr(z)[0])
    crit = Criterion(cfg, q)
    priors = cfg["priors"]
    calendars = reference_calendars(cfg, rng)
    with Timer() as timer:
        centre = prior_point(next(iter(priors.values())), cfg)
        calendars["local, prior centre, penalty 0"] = optimise(
            crit, centre, 0.0, cfg, rng
        )
        for name, spec in priors.items():
            draws = draw_prior(spec, cfg["draws_design"], rng, cfg)
            for penalty in cfg["penalties"]:
                key = f"pseudo-Bayes, {name}, penalty {penalty:g}"
                calendars[key] = optimise(crit, draws, penalty, cfg, rng)
        rows = []
        for prior_name, spec in priors.items():
            draws = draw_prior(spec, cfg["draws_evaluation"], rng, cfg)
            for cal_name, x in calendars.items():
                rv = np.asarray(crit.rel_var(jnp.asarray(x), draws))
                ls = np.asarray(crit.loss(jnp.asarray(x), draws))
                rows.append(
                    {
                        "calendar": cal_name,
                        "prior": prior_name,
                        "geo_mean_rel_sd": float(np.exp(0.5 * np.mean(np.log(rv)))),
                        "median_rel_sd": float(np.median(np.sqrt(rv))),
                        "p90_rel_sd": float(np.quantile(np.sqrt(rv), 0.9)),
                        "mean_loss": float(np.mean(ls)),
                    }
                )
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "pseudo_bayes_design.csv", index=False)
    pd.DataFrame({k: v / cfg["x_bar"] for k, v in calendars.items()}).to_csv(
        out_dir / "calendars.csv", index_label="week"
    )
    plot(calendars, cfg, fig_dir)
    write_tex(table, list(priors), fig_dir)
    write_priors_tex(priors, fig_dir)
    write_meta(
        out_dir / "pseudo_bayes_design.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    pd.set_option("display.width", 200)
    print(
        table.pivot(index="calendar", columns="prior", values="geo_mean_rel_sd").round(
            3
        )
    )
    print(table.pivot(index="calendar", columns="prior", values="mean_loss").round(4))
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/pseudo_bayes_design.yaml"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/pseudo_bayes_design"
    )
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
