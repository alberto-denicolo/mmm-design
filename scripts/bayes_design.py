"""Fully Bayesian design criteria for spend calendars.

For every candidate calendar and prior, on one set of prior draws, computes

* U1: the prior mean of the log Cramer-Rao relative variance of the marginal
  ROAS (the pseudo-Bayesian criterion);
* U2: the preposterior mean of the log relative posterior variance of the
  marginal ROAS, with the posterior approximated by Laplace at each simulated
  data set;
* the expected information gain about all four parameters (nested Monte
  Carlo with Laplace importance sampling) and its Laplace approximation for
  logit alpha alone.

A second part measures the bias of nested Monte Carlo against the inner
sample size, with prior and with Laplace inner draws, and the Richardson
extrapolation of each to remove the O(1/M) term.

    python scripts/bayes_design.py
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

from mmm_design.bayes import (  # noqa: E402
    Prior,
    laplace_limit,
    laplace_summaries,
    natural_params,
    nested_eig,
    prior_var_logit_alpha,
)
from mmm_design.finite import nuisance_matrix  # noqa: E402
from mmm_design.hill_model import relative_variance  # noqa: E402
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
STYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"


def make_prior(spec):
    a, s, r, c = spec["alpha"], spec["shape"], spec["ratio"], spec["contribution"]
    return Prior.from_moments(
        a["mean"],
        a["sd"],
        (s["median"], s["log_sd"]),
        (r["median"], r["log_sd"]),
        (c["median"], c["log_sd"]),
    )


def load_calendars(cfg):
    """Calendars in spend units, the shrunk versions appended."""
    table = pd.read_csv(ROOT / cfg["calendars_from"], index_col="week")
    x_bar = cfg["x_bar"]
    calendars = {name: x_bar * table[name].to_numpy() for name in table.columns}
    for name in cfg["shrunk_calendars"]:
        for a in cfg["amplitudes"]:
            x = calendars[name]
            calendars[f"{name}, amplitude {a:g}"] = x_bar + a * (x - x_bar)
    return calendars


def make_summaries(prior, cfg, q):
    """Per-draw criteria for one calendar, compiled once per prior.

    Compiling once and reusing the function for every calendar keeps memory
    flat; tracing the nested estimator afresh for each calendar does not.
    """
    x_bar, sigma = cfg["x_bar"], cfg["noise_sd"]
    log_prior_var = jnp.log(prior_var_logit_alpha(prior))

    @jax.jit
    def per_draw(x, phis, keys):
        log_cr = jax.vmap(
            lambda p: jnp.log(
                relative_variance(x, natural_params(p, x_bar), x_bar, q, sigma)
            )
        )(phis)
        log_post, log_var_alpha = jax.vmap(
            lambda p, k: laplace_summaries(p, k, x, x_bar, q, sigma, prior)
        )(phis, keys)
        eig = nested_eig(
            phis, keys, x, x_bar, q, sigma, prior, cfg["inner_draws"], "laplace"
        )
        return log_cr, log_post, eig, 0.5 * (log_prior_var - log_var_alpha)

    def summaries(x, phis, keys, keep_draws=False):
        log_cr, log_post, eig, eig_alpha = (
            np.asarray(a) for a in per_draw(x, phis, keys)
        )
        if keep_draws:
            return {"U1": log_cr, "U2": log_post, "eig": eig}
        n = len(log_cr)
        return {
            "U1": float(log_cr.mean()),
            "U2": float(log_post.mean()),
            "U2_se": float(log_post.std() / np.sqrt(n)),
            "eig": float(eig.mean()),
            "eig_se": float(eig.std() / np.sqrt(n)),
            "eig_alpha": float(eig_alpha.mean()),
        }

    return summaries


def bias_study(calendars, priors, cfg, q, key):
    spec = cfg["bias_study"]
    x = jnp.asarray(calendars[spec["calendar"]])
    prior = priors[spec["prior"]]
    k_out, k_keys = jax.random.split(key)
    n = spec["outer_draws"]
    phis = prior.sample_phi(k_out, n)
    keys = jax.random.split(k_keys, n)

    def run(inner, proposal):
        e = nested_eig(
            phis, keys, x, cfg["x_bar"], q, cfg["noise_sd"], prior, inner, proposal
        )
        return np.asarray(e)

    # Common outer draws and data sets: the differences between estimators
    # are then free of the outer Monte Carlo noise.
    reference = run(spec["reference_inner"], "laplace")
    rows = []
    for proposal, sizes in (
        ("prior", spec["prior_inner"]),
        ("laplace", spec["laplace_inner"]),
    ):
        for m in sizes:
            d = run(m, proposal) - reference
            rows.append(
                {
                    "proposal": proposal,
                    "inner": m,
                    "bias": float(d.mean()),
                    "bias_se": float(d.std() / np.sqrt(n)),
                }
            )
    table = pd.DataFrame(rows)
    # Richardson extrapolation on consecutive sizes M < kM: if the bias is
    # b / M + o(1 / M), then (k E(kM) - E(M)) / (k - 1) has bias o(1 / M).
    rich = []
    for proposal, sub in table.groupby("proposal", sort=False):
        sub = sub.sort_values("inner")
        for (m, b), (km, kb) in zip(
            sub[["inner", "bias"]].values[:-1],
            sub[["inner", "bias"]].values[1:],
            strict=True,
        ):
            k = km / m
            rich.append(
                {
                    "proposal": proposal,
                    "inner": int(m),
                    "bias": (k * kb - b) / (k - 1),
                }
            )
    return table, pd.DataFrame(rich), float(reference.mean())


def amplitude_curve(table, prior_name, calendar, column):
    """(amplitudes, values) for a calendar and its shrunk versions, 1 = full."""
    sub = table[table.prior == prior_name]
    rows = sub[sub.calendar.str.startswith(calendar)]
    amp = [
        float(c.rsplit("amplitude ", 1)[1]) if "amplitude" in c else 1.0
        for c in rows.calendar
    ]
    order = np.argsort(amp)
    return np.asarray(amp)[order], rows[column].to_numpy()[order]


def plot_criteria(table, priors, cfg, fig_dir):
    fig, axes = plt.subplots(1, len(priors), figsize=(7.2, 2.7), sharey=True)
    for ax, (prior_name, prior) in zip(axes, priors.items(), strict=True):
        for i, calendar in enumerate(cfg["shrunk_calendars"]):
            for column, ls, marker in (("U1", "-", "o"), ("U2", "--", "s")):
                amp, val = amplitude_curve(table, prior_name, calendar, column)
                ax.plot(
                    amp,
                    val,
                    color=SERIES[i],
                    ls=ls,
                    marker=marker,
                    ms=3.5,
                    lw=1.3,
                    label=f"{column}, {calendar}",
                )
        limit = float(laplace_limit(prior, cfg["x_bar"]))
        ax.axhline(limit, color=MUTED, lw=0.9, ls=":")
        ax.set_xscale("log")
        ax.set_title(f"{prior_name} prior", fontsize=8, color=INK)
        ax.set_xlabel("amplitude of spend variation", fontsize=8, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK)
    axes[0].set_ylabel("criterion (log relative variance)", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=7,
        frameon=False,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(fig_dir / "bayes_criteria.pdf")
    plt.close(fig)


def plot_bias(bias, rich, fig_dir):
    # Two panels: the two estimators differ by two orders of magnitude.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    panels = (("prior", "prior inner draws"), ("laplace", "Laplace-t inner draws"))
    for ax, (proposal, title) in zip(axes, panels, strict=True):
        sub = bias[bias.proposal == proposal]
        ax.errorbar(
            sub.inner,
            sub.bias,
            yerr=2 * sub.bias_se,
            color=SERIES[0],
            ls=STYLES[0],
            marker=MARKERS[0],
            ms=4,
            lw=1.4,
            capsize=2,
            label="nested Monte Carlo",
        )
        r = rich[rich.proposal == proposal]
        ax.plot(
            r.inner,
            r.bias,
            color=SERIES[1],
            ls=STYLES[1],
            marker=MARKERS[1],
            ms=4,
            lw=1.4,
            label="Richardson",
        )
        ax.axhline(0.0, color=MUTED, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("inner draws $M$", fontsize=8, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK)
    axes[0].set_ylabel("bias of EIG estimate (nats)", fontsize=8, color=INK)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "bayes_nested_bias.pdf")
    plt.close(fig)


def write_table_tex(table, prior_names, fig_dir):
    cols = "l" + "rrr" * len(prior_names)
    head = " & ".join(rf"\multicolumn{{3}}{{c}}{{{p}}}" for p in prior_names)
    sub = " & ".join([r"$U_1$ & $U_2$ & EIG"] * len(prior_names))
    lines = [
        "% Generated by scripts/bayes_design.py; do not edit by hand.",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        rf"calendar & {head} \\",
        rf" & {sub} \\",
        r"\midrule",
    ]
    for name, rows in table.groupby("calendar", sort=False):
        cells = []
        for p in prior_names:
            r = rows[rows.prior == p].iloc[0]
            cells += [f"{r.U1:.2f}", f"{r.U2:.2f}", f"{r.eig:.2f}"]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (fig_dir / "bayes_table.tex").write_text("\n".join(lines), encoding="utf-8")


def rank_agreement(table, prior_name, include_shrunk):
    sub = table[table.prior == prior_name]
    if not include_shrunk:
        sub = sub[~sub.calendar.str.contains("amplitude")]
    return float(sub.U1.rank().corr(sub.U2.rank()))


def discordant_share(table, prior_name):
    """Share of calendar pairs that U1 and U2 order differently."""
    sub = table[table.prior == prior_name]
    u1, u2 = sub.U1.to_numpy(), sub.U2.to_numpy()
    i, j = np.triu_indices(len(sub), k=1)
    return float(np.mean(np.sign(u1[i] - u1[j]) != np.sign(u2[i] - u2[j])))


def write_numbers_tex(table, bias, rich, reference, priors, cfg, fig_dir):
    def cell(cal, prior, col):
        r = table[(table.calendar == cal) & (table.prior == prior)]
        return float(r[col].iloc[0])

    plain = bias[bias.proposal == "prior"].set_index("inner")
    lap = bias[bias.proposal == "laplace"].set_index("inner")
    shrunk = "slow sinusoid, amplitude 0.05"
    slow = "slow sinusoid"
    designed = "pseudo-Bayes, vague, penalty 0"
    lap_rich = rich[rich.proposal == "laplace"].set_index("inner")
    slow_04 = slow + ", amplitude 0.4"
    macros = {
        "BayesRankFullVague": f"{rank_agreement(table, 'vague', False):.2f}",
        "BayesRankAllVague": f"{rank_agreement(table, 'vague', True):.2f}",
        "BayesRankAllTight": f"{rank_agreement(table, 'tight', True):.2f}",
        "BayesGapShrunkModerate": (
            f"{cell(shrunk, 'moderate', 'U1') - cell(shrunk, 'moderate', 'U2'):.1f}"
        ),
        "BayesGapSlowModerate": (
            f"{cell(slow, 'moderate', 'U1') - cell(slow, 'moderate', 'U2'):.2f}"
        ),
        "BayesDiscordantModerate": f"{100 * discordant_share(table, 'moderate'):.0f}",
        "BayesDiscordantVague": f"{100 * discordant_share(table, 'vague'):.0f}",
        "BayesUTwoSlowShrunk": f"{cell(slow_04, 'moderate', 'U2'):.2f}",
        "BayesUTwoDesignedShrunk": (
            f"{cell(designed + ', amplitude 0.4', 'moderate', 'U2'):.2f}"
        ),
        "BayesUOneSlowShrunk": f"{cell(slow_04, 'moderate', 'U1'):.2f}",
        "BayesUOneDesignedShrunk": (
            f"{cell(designed + ', amplitude 0.4', 'moderate', 'U1'):.2f}"
        ),
        "BayesEigReference": f"{reference:.2f}",
        "BayesBiasPlainSmall": f"{plain.bias.iloc[0]:.2f}",
        "BayesBiasPlainLarge": f"{plain.bias.iloc[-1]:.2f}",
        "BayesPlainLargeM": f"{int(plain.index[-1])}",
        "BayesBiasLaplaceSmall": f"{lap.bias.iloc[0]:.3f}",
        "BayesLaplaceSmallM": f"{int(lap.index[0])}",
        "BayesBiasLaplaceLarge": f"{lap.bias.iloc[-1]:.3f}",
        "BayesLaplaceLargeM": f"{int(lap.index[-1])}",
        "BayesRichLaplaceSmall": f"{lap_rich.bias.iloc[0]:.3f}",
    }
    for name, spec in cfg["priors"].items():
        label = name.capitalize()
        macros[f"BayesContribSd{label}"] = f"{spec['contribution']['log_sd']:g}"
        macros[f"BayesLimit{label}"] = (
            f"{float(laplace_limit(priors[name], cfg['x_bar'])):.2f}"
        )
        for amp in (0.01, 0.05):
            tag = "One" if amp == 0.01 else "Five"
            cal = f"slow sinusoid, amplitude {amp:g}"
            macros[f"BayesUTwoSlowAmp{tag}{label}"] = f"{cell(cal, name, 'U2'):.2f}"
    macros["BayesOuterDraws"] = str(cfg["outer_draws"])
    macros["BayesInnerDraws"] = str(cfg["inner_draws"])
    macros["BayesBiasOuterDraws"] = str(cfg["bias_study"]["outer_draws"])
    macros["BayesReferenceInner"] = str(cfg["bias_study"]["reference_inner"])
    lines = ["% Generated by scripts/bayes_design.py; do not edit by hand."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (fig_dir / "bayes_numbers.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    key = jax.random.PRNGKey(cfg["seed"])
    z = nuisance_matrix(
        cfg["n_weeks"], cfg["nuisance"]["trend"], cfg["nuisance"]["n_fourier"]
    )
    q = jnp.asarray(np.linalg.qr(z)[0])
    priors = {name: make_prior(spec) for name, spec in cfg["priors"].items()}
    calendars = load_calendars(cfg)
    with Timer() as timer:
        rows = []
        for prior_name, prior in priors.items():
            # The same draws and data seeds for every calendar under one prior,
            # so that calendar comparisons are paired.
            key, k_out, k_keys = jax.random.split(key, 3)
            phis = prior.sample_phi(k_out, cfg["outer_draws"])
            keys = jax.random.split(k_keys, cfg["outer_draws"])
            summaries = make_summaries(prior, cfg, q)
            for cal_name, x in calendars.items():
                s = summaries(jnp.asarray(x), phis, keys)
                rows.append({"calendar": cal_name, "prior": prior_name, **s})
                print(prior_name, cal_name, {k: round(v, 3) for k, v in s.items()})
        table = pd.DataFrame(rows)
        key, k_bias = jax.random.split(key)
        bias, rich, reference = bias_study(calendars, priors, cfg, q, k_bias)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "bayes_design.csv", index=False)
    bias.to_csv(out_dir / "nested_bias.csv", index=False)
    rich.to_csv(out_dir / "nested_bias_richardson.csv", index=False)
    plot_criteria(table, priors, cfg, fig_dir)
    plot_bias(bias, rich, fig_dir)
    write_table_tex(table, list(priors), fig_dir)
    write_numbers_tex(table, bias, rich, reference, priors, cfg, fig_dir)
    write_meta(
        out_dir / "bayes_design.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    print(bias)
    print(rich)
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/bayes_design.yaml"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/bayes_design")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
