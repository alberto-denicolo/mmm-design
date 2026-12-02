"""Summarise the coverage study across the libraries fitted so far.

Reads the shards of every library in ``results/coverage_*/shards`` (and the
folder given with --shards), adds the Cramer-Rao standard deviation of the
long-run marginal ROAS at the true parameters, and reports for each library,
calendar and true operating point the coverage of the central 50% and 90%
intervals, the relative error of the posterior median and the posterior sd
against the Cramer-Rao bound. Runs in the core environment.

    python scripts/coverage_summary.py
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

from mmm_design.coverage import calendars, nuisance  # noqa: E402
from mmm_design.hill_model import (  # noqa: E402
    parameters_from_operating_point,
    relative_variance,
)
from mmm_design.meta import load_config  # noqa: E402

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
STYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"
LIBRARIES = ["own model", "PyMC-Marketing", "Meridian"]
PREFIX = {"own model": "Own", "PyMC-Marketing": "Pymc", "Meridian": "Meridian"}


def load(extra):
    folders = set(ROOT.glob("results/coverage_*/shards"))
    if extra is not None:
        folders.add(extra.resolve())
    files = sorted(f for d in folders for f in d.glob("shard_*.csv"))
    if not files:
        raise SystemExit("no coverage shards found")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def cramer_rao_sd(table, cfg):
    """Cramer-Rao sd of g_m for each (calendar, alpha, ratio) in the table."""
    design = load_config(ROOT / cfg["design_config"])
    spend = calendars(cfg, design, ROOT)
    q = jnp.asarray(np.linalg.qr(nuisance(cfg))[0])
    out = {}
    for cal, alpha, ratio in (
        table[["calendar", "alpha", "ratio"]].drop_duplicates().itertuples(index=False)
    ):
        x = jnp.asarray(spend[cal])
        params = parameters_from_operating_point(
            alpha, cfg["shape"], ratio, cfg["x_bar"], cfg["contribution"]
        )
        rel = relative_variance(x, params, cfg["x_bar"], q, cfg["noise_sd"])
        out[(cal, alpha, ratio)] = float(jnp.sqrt(rel))
    keys = zip(table.calendar, table.alpha, table.ratio, strict=True)
    return np.array([out[k] for k in keys]) * table.g_true.to_numpy()


def add_columns(table, cfg):
    table = table.copy()
    table["cover50"] = (table.g_q25 <= table.g_true) & (table.g_true <= table.g_q75)
    table["cover90"] = (table.g_q05 <= table.g_true) & (table.g_true <= table.g_q95)
    table["rel_error"] = (table.g_q50 - table.g_true) / table.g_true
    table["cr_sd"] = cramer_rao_sd(table, cfg)
    table["sd_ratio"] = table.g_sd / table.cr_sd
    table["divergent"] = table.divergences > 0
    return table


def summarise(table, keys):
    return (
        table.groupby(keys, sort=False)
        .agg(
            n=("task", "size"),
            cover50=("cover50", "mean"),
            cover90=("cover90", "mean"),
            median_rel_error=("rel_error", "median"),
            median_sd_ratio=("sd_ratio", "median"),
            divergent_share=("divergent", "mean"),
            median_seconds=("seconds", "median"),
        )
        .reset_index()
    )


def plot(by_point, fig_dir):
    libraries = [lib for lib in LIBRARIES if lib in set(by_point.library)]
    cals = list(dict.fromkeys(by_point.calendar))
    fig, axes = plt.subplots(
        2, len(libraries), figsize=(2.6 * len(libraries) + 0.6, 4.6), squeeze=False
    )
    for j, lib in enumerate(libraries):
        for i, cal in enumerate(cals):
            sub = by_point[(by_point.library == lib) & (by_point.calendar == cal)]
            sub = sub.sort_values("ratio")
            style = dict(color=SERIES[i], ls=STYLES[i], marker=MARKERS[i], ms=4, lw=1.3)
            axes[0, j].plot(sub.ratio, sub.cover90, label=cal, **style)
            axes[1, j].plot(sub.ratio, 100 * sub.median_rel_error, **style)
        axes[0, j].axhline(0.9, color=MUTED, lw=0.8, ls="--")
        axes[1, j].axhline(0.0, color=MUTED, lw=0.8)
        axes[0, j].set_ylim(-0.02, 1.02)
        axes[0, j].set_title(lib, fontsize=8.5, color=INK)
        for ax in axes[:, j]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(by_point.ratio.unique()))
            ax.set_xticklabels([f"{r:g}" for r in sorted(by_point.ratio.unique())])
            ax.grid(True, color=GRID, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=7, colors=INK)
        axes[1, j].set_xlabel(r"true operating point $\bar A/K$", fontsize=8, color=INK)
    axes[0, 0].set_ylabel("coverage of 90% interval", fontsize=8, color=INK)
    axes[1, 0].set_ylabel("median error of posterior median (%)", fontsize=8, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(fig_dir / "coverage.pdf")
    plt.close(fig)


def write_tex(by_calendar, fig_dir):
    lines = [
        "% Generated by scripts/coverage_summary.py; do not edit by hand.",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"library & calendar & 50\% cov. & 90\% cov. & median error"
        r" & sd / CR & div.\ \% \\",
        r"\midrule",
    ]
    for r in by_calendar.itertuples():
        lines.append(
            f"{r.library} & {r.calendar} & {r.cover50:.2f} & {r.cover90:.2f}"
            f" & {100 * r.median_rel_error:+.0f}\\% & {r.median_sd_ratio:.2f}"
            f" & {100 * r.divergent_share:.0f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (fig_dir / "coverage_table.tex").write_text("\n".join(lines), encoding="utf-8")


def write_numbers(table, by_library_point, fig_dir):
    macros = {}
    for lib, sub in table.groupby("library"):
        p = PREFIX[lib]
        macros[f"Cov{p}Cover"] = f"{sub.cover90.mean():.2f}"
        macros[f"Cov{p}Fits"] = str(len(sub))
        macros[f"Cov{p}SdRatio"] = f"{sub.sd_ratio.median():.2f}"
        macros[f"Cov{p}Seconds"] = f"{sub.seconds.median():.1f}"
        pts = by_library_point[by_library_point.library == lib].set_index("ratio")
        for ratio, name in ((pts.index.min(), "Low"), (pts.index.max(), "High")):
            macros[f"Cov{p}Cover{name}"] = f"{pts.loc[ratio, 'cover90']:.2f}"
            macros[f"Cov{p}Error{name}"] = (
                f"{100 * pts.loc[ratio, 'median_rel_error']:.0f}"
            )
    lines = ["% Generated by scripts/coverage_summary.py; do not edit by hand."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (fig_dir / "coverage_numbers.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main(config_path, shards, out_dir, fig_dir):
    cfg = load_config(config_path)
    table = add_columns(load(shards), cfg)
    order = {lib: i for i, lib in enumerate(LIBRARIES)}
    table = table.sort_values(["library", "task"], key=lambda c: c.map(order).fillna(c))
    by_calendar = summarise(table, ["library", "calendar"])
    by_point = summarise(table, ["library", "calendar", "ratio"])
    by_library_point = summarise(table, ["library", "ratio"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "fits.csv", index=False)
    by_calendar.to_csv(out_dir / "by_calendar.csv", index=False)
    by_point.to_csv(out_dir / "by_operating_point.csv", index=False)
    plot(by_point, fig_dir)
    write_tex(by_calendar, fig_dir)
    write_numbers(table, by_library_point, fig_dir)
    pd.set_option("display.width", 200)
    print(by_calendar.round(3).to_string())
    print(by_library_point.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/coverage.yaml")
    parser.add_argument("--shards", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results/coverage")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.shards, args.out, args.figures)
