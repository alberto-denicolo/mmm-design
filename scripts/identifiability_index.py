"""Identifiability index of historical spend in example MMM datasets.

For each dataset and channel c, with every channel's spend divided by its
mean, the index is

    exp( E_prior log V_c(historical) - E_prior log V_c(x*) ),

where V_c is the Cramer-Rao relative variance of the long-run marginal ROAS of
channel c in the multichannel Hill model (all (beta, K, s, alpha) unknown,
intercept, trend, Fourier terms and the dataset's controls profiled out), and
x* is the calendar of channel c that minimises E_prior log V_c with the same
budget and the same spend range, the other channels kept at their history.
It is a variance ratio: its square root is how many times wider the bound on
the ROAS is with the history than with the best calendar. It does not depend
on effect sizes or on the noise level (``mmm_design.identifiability``).

    python scripts/identifiability_index.py
"""

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mmm_design.identifiability import (  # noqa: E402
    channel_parameters,
    nuisance_basis,
    relative_variances,
)
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pseudo_bayes_design import project  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"


def load_dataset(spec):
    data = pd.read_csv(ROOT / spec["file"])
    spend = data[list(spec["channels"])].to_numpy(dtype=float).T
    controls = [data[c].to_numpy(dtype=float) for c in spec.get("controls", [])]
    if "event_column" in spec:
        events = data[spec["event_column"]].astype(str)
        controls += [
            (events == v).to_numpy(dtype=float) for v in sorted(set(events) - {"na"})
        ]
    controls = np.column_stack(controls) if controls else None
    return spend / spend.mean(axis=1, keepdims=True), controls


def draw_prior(spec, n_ch, n, rng):
    """Parameters (n, C, 4), drawn independently for every channel."""
    m, sd = spec["alpha"]["mean"], spec["alpha"]["sd"]
    k = m * (1 - m) / sd**2 - 1
    alpha = np.clip(rng.beta(m * k, (1 - m) * k, (n, n_ch)), 0.02, 0.95)
    shape = spec["shape"]["median"] * np.exp(
        spec["shape"]["log_sd"] * rng.normal(size=(n, n_ch))
    )
    ratio = spec["ratio"]["median"] * np.exp(
        spec["ratio"]["log_sd"] * rng.normal(size=(n, n_ch))
    )
    return channel_parameters(alpha, shape, ratio)


def make_criterion(q, n_ch):
    x_bar = jnp.ones(n_ch)

    @jax.jit
    def log_rel_var(spend, draws):
        """log V for every draw and channel: (n, C)."""
        return jnp.log(
            jax.vmap(lambda p: relative_variances(spend, p, x_bar, q))(draws)
        )

    def objective(x_c, spend, c, draws):
        return jnp.mean(log_rel_var(spend.at[c].set(x_c), draws)[:, c])

    value_and_grad = jax.jit(jax.value_and_grad(objective), static_argnums=2)
    return log_rel_var, value_and_grad


def optimise(value_and_grad, spend, c, draws, cap, cfg, rng):
    """Projected gradient over channel c's calendar, mean 1 and 0 <= x <= cap."""
    n_weeks = spend.shape[1]
    starts = [np.asarray(spend[c])] + [
        project(1 + 0.5 * rng.normal(size=n_weeks), 1.0, cap)
        for _ in range(cfg["restarts"])
    ]
    best_f, best_x = np.inf, None
    for x in starts:
        x = project(np.asarray(x, dtype=float), 1.0, cap)
        f, g = value_and_grad(jnp.asarray(x), spend, c, draws)
        f, step = float(f), 0.05
        for _ in range(cfg["iterations"]):
            g = np.asarray(g)
            scale = np.abs(g).max()
            if not np.isfinite(scale) or scale == 0:
                break
            for _ in range(25):
                cand = project(x - step * g / scale, 1.0, cap)
                fc, gc = value_and_grad(jnp.asarray(cand), spend, c, draws)
                if float(fc) < f:
                    x, f, g, step = cand, float(fc), gc, step * 1.2
                    break
                step *= 0.5
            else:
                break
        if f < best_f:
            best_f, best_x = f, x
    return best_x


def describe(spend, c):
    x = spend[c]
    others = np.delete(spend, c, axis=0)
    corr = max((abs(np.corrcoef(x, o)[0, 1]) for o in others), default=0.0)
    return {
        "cv": float(x.std()),
        "zero_share": float(np.mean(x == 0)),
        "max_abs_corr": float(corr),
    }


def plot(table, calendars, fig_dir):
    """History and best calendar of the channel with the largest index, per dataset."""
    first = table[table.prior == table.prior.iloc[0]]
    top = first.loc[first.groupby("dataset", sort=False)["index"].idxmax()]
    chosen = {
        (r.dataset, r.channel): calendars[(r.dataset, r.channel)]
        for r in top.itertuples()
    }
    fig, axes = plt.subplots(len(chosen), 1, figsize=(7.4, 1.9 * len(chosen)))
    for ax, ((label, channel), (hist, best)) in zip(axes, chosen.items(), strict=True):
        weeks = np.arange(1, len(hist) + 1)
        ax.plot(weeks, hist, color=MUTED, lw=1.0, label="historical")
        ax.plot(
            weeks, best, color=SERIES[0], lw=1.3, label="best, same budget and range"
        )
        idx = table[(table.dataset == label) & (table.channel == channel)]
        value = float(idx[idx.prior == idx.prior.iloc[0]]["index"].iloc[0])
        ax.set_title(f"{label}, {channel}: index {value:.1f}", fontsize=8, color=INK)
        ax.set_ylabel("spend / mean", fontsize=7.5, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=7, frameon=False)
    axes[-1].set_xlabel("week", fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "identifiability_calendars.pdf")
    plt.close(fig)


def write_tex(table, prior_names, fig_dir, meridian=None):
    """Table of the index; Meridian's score and relative width if available."""
    extra = meridian is not None
    head = " & ".join(f"index ({p})" for p in prior_names)
    if extra:
        head += r" & Meridian score & width ratio"
    n_cols = 6 + len(prior_names) + 2 * extra
    lines = [
        r"\begin{tabular}{ll" + "r" * (n_cols - 2) + "}",
        r"\toprule",
        f"dataset & channel & weeks & CV & zero weeks & max $|\\rho|$ & {head} \\\\",
        r"\midrule",
    ]
    first = table[table.prior == prior_names[0]]
    for _, r in first.iterrows():
        cells = [
            f"{r.dataset}",
            f"{r.channel}",
            f"{r.weeks}",
            f"{r.cv:.2f}",
            f"{100 * r.zero_share:.0f}\\%",
            f"{r.max_abs_corr:.2f}",
        ]
        for p in prior_names:
            sel = (
                (table.dataset == r.dataset)
                & (table.channel == r.channel)
                & (table.prior == p)
            )
            cells.append(f"{float(table[sel]['index'].iloc[0]):.1f}")
        if extra:
            m = meridian[
                (meridian.dataset == r.dataset) & (meridian.channel == r.channel)
            ]
            if len(m):
                cells += [
                    f"{float(m.calibration_score.iloc[0]):.0f}",
                    f"{float(m.relative_width_ratio.iloc[0]):.2f}",
                ]
            else:
                cells += ["--", "--"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (fig_dir / "identifiability_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    main = table[table.prior == prior_names[0]]
    macros = {
        "IdIndexMin": f"{main['index'].min():.1f}",
        "IdIndexMax": f"{main['index'].max():.1f}",
        "IdSdRatioMax": f"{np.sqrt(main['index'].max()):.1f}",
        "IdChannels": str(len(main)),
    }
    for label, tag in (
        ("PyMC-Marketing", "Pymc"),
        ("Robyn", "Robyn"),
        ("Meridian", "Meridian"),
    ):
        sub = main[main.dataset == label]["index"]
        if len(sub):
            macros[f"IdIndex{tag}Min"] = f"{sub.min():.1f}"
            macros[f"IdIndex{tag}Max"] = f"{sub.max():.1f}"
    if extra:
        macros["IdMerScoreMin"] = f"{meridian.calibration_score.min():.0f}"
        macros["IdMerScoreMax"] = f"{meridian.calibration_score.max():.0f}"
        own = meridian[meridian.dataset == "Meridian"].relative_width_ratio
        if len(own):
            macros["IdMerWidthMin"] = f"{own.min():.2f}"
            macros["IdMerWidthMax"] = f"{own.max():.2f}"
    lines = ["% Generated by scripts/identifiability_index.py; do not edit by hand."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (fig_dir / "identifiability_numbers.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["seed"])
    rows, calendars, saved = [], {}, {}
    with Timer() as timer:
        for name, spec in cfg["datasets"].items():
            spend, controls = load_dataset(spec)
            n_ch, n_weeks = spend.shape
            nuis = cfg["nuisance"]
            q = jnp.asarray(
                nuisance_basis(n_weeks, controls, nuis["trend"], nuis["n_fourier"])
            )
            log_rel_var, value_and_grad = make_criterion(q, n_ch)
            design_draws = draw_prior(
                cfg["priors"][cfg["design_prior"]], n_ch, cfg["draws_design"], rng
            )
            eval_draws = {
                p: draw_prior(s, n_ch, cfg["draws_evaluation"], rng)
                for p, s in cfg["priors"].items()
            }
            spend_j = jnp.asarray(spend)
            hist = {
                p: np.asarray(log_rel_var(spend_j, d)) for p, d in eval_draws.items()
            }
            for c, channel in enumerate(spec["channels"].values()):
                cap = max(cfg["spend_cap_min"], float(spend[c].max()))
                best = optimise(value_and_grad, spend_j, c, design_draws, cap, cfg, rng)
                calendars[(spec["label"], channel)] = (spend[c], best)
                saved[f"{name}/{channel}"] = best
                for p, draws in eval_draws.items():
                    opt = np.asarray(
                        log_rel_var(spend_j.at[c].set(jnp.asarray(best)), draws)
                    )
                    rows.append(
                        {
                            "dataset": spec["label"],
                            "channel": channel,
                            "prior": p,
                            "weeks": n_weeks,
                            "cap": cap,
                            "index": float(np.exp(np.mean(hist[p][:, c] - opt[:, c]))),
                            "index_q10": float(
                                np.exp(np.quantile(hist[p][:, c] - opt[:, c], 0.1))
                            ),
                            "index_q90": float(
                                np.exp(np.quantile(hist[p][:, c] - opt[:, c], 0.9))
                            ),
                            **describe(spend, c),
                        }
                    )
                value = rows[-len(eval_draws)]["index"]
                print(f"{spec['label']}, {channel}: {value:.2f}", flush=True)
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "identifiability_index.csv", index=False)
    np.savez(out_dir / "best_calendars.npz", **saved)
    plot(table, calendars, fig_dir)
    scores = out_dir / "channel_score_meridian.csv"
    meridian = pd.read_csv(scores) if scores.exists() else None
    write_tex(table, list(cfg["priors"]), fig_dir, meridian)
    write_meta(
        out_dir / "identifiability_index.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/identifiability_index.yaml"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/identifiability_index"
    )
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
