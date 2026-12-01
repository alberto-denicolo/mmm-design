"""Summarise simulation-based calibration shards: tests, coverage, figures.

Reads every ``shard_*.csv`` in the shards folder, checks the ranks of each
test quantity for uniformity (simultaneous ECDF band and chi-squared), reads
interval coverage off the ranks, and summarises sampler diagnostics. Runs in
the core environment.

    python scripts/sbc_summary.py --shards results/sbc_numpyro/shards
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mmm_design.sbc import (  # noqa: E402
    central_coverage,
    chi2_uniformity,
    ecdf_band,
    ecdf_test,
)

ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID, BAND = "#1f1f1e", "#8a8984", "#e6e5e0", "#efeee9"
LABELS = {
    "logit_alpha": r"logit $\alpha$",
    "log_s": r"$\log s$",
    "log_r": r"$\log r$",
    "log_c": r"$\log c$",
    "g_m": r"$g_m$",
    "roi_m": "ROI",
    "log_lik": "log-lik.",
}


def load(shards_dir):
    files = sorted(shards_dir.glob("shard_*.csv"))
    if not files:
        raise SystemExit(f"no shard files in {shards_dir}")
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    meta = json.loads(files[0].with_suffix(".meta.json").read_text(encoding="utf-8"))
    return table.sort_values("task").reset_index(drop=True), meta


def summarise(table, max_rank, quantities, headline):
    rows = []
    for (prior, cal), sub in table.groupby(["prior", "calendar"], sort=False):
        row = {"prior": prior, "calendar": cal, "n": len(sub)}
        for qn in quantities:
            ranks = sub[f"rank_{qn}"].to_numpy()
            row[f"ecdf_{qn}"] = ecdf_test(ranks, max_rank)
            row[f"chi2_{qn}"] = chi2_uniformity(ranks, max_rank)
        g = sub[f"rank_{headline}"].to_numpy()
        row["cover50"] = central_coverage(g, max_rank, 0.5)
        row["cover90"] = central_coverage(g, max_rank, 0.9)
        row["divergent_share"] = float(np.mean(sub.divergences > 0))
        row["rhat_bad_share"] = float(np.mean(sub.max_rhat > 1.01))
        row["median_min_ess"] = float(sub.min_ess.median())
        row["median_seconds"] = float(sub.seconds.median())
        # Only some fit scripts record these.
        if "depth_saturated" in sub:
            row["depth_saturated"] = float(sub.depth_saturated.mean())
        if "data_scale_ratio" in sub:
            row["median_data_scale_ratio"] = float(sub.data_scale_ratio.median())
        if "kpi_scaled_sd" in sub:
            row["median_kpi_scaled_sd"] = float(sub.kpi_scaled_sd.median())
            row["median_abs_kpi_scaled_mean"] = float(
                sub.kpi_scaled_mean.abs().median()
            )
        if "log_cr_rel_var" in sub:
            row["median_gap_post_cr"] = float(
                (sub.log_post_rel_var - sub.log_cr_rel_var).median()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def label(name):
    return LABELS.get(name, name)


def plot(table, max_rank, fig_dir, stem, headline):
    priors = list(dict.fromkeys(table.prior))
    calendars = list(dict.fromkeys(table.calendar))
    fig, axes = plt.subplots(
        len(calendars),
        len(priors),
        figsize=(0.4 + 3.3 * len(priors), 1.35 * len(calendars) + 0.4),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for i, cal in enumerate(calendars):
        for j, prior in enumerate(priors):
            ax = axes[i, j]
            sub = table[(table.prior == prior) & (table.calendar == cal)]
            n = len(sub)
            z, expected, lower, upper = ecdf_band(n, max_rank)
            ax.fill_between(
                z, (lower - expected) / n, (upper - expected) / n, color=BAND, lw=0
            )
            for k, (qn, ls) in enumerate(((headline, "-"), ("log_lik", "--"))):
                u = np.sort((sub[f"rank_{qn}"].to_numpy() + 0.5) / (max_rank + 1))
                c = np.searchsorted(u, z, side="right")
                ax.plot(
                    z,
                    (c - expected) / n,
                    color=SERIES[k],
                    ls=ls,
                    lw=1.2,
                    label=label(qn),
                )
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.grid(True, color=GRID, lw=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=6.5, colors=INK)
            if i == 0:
                ax.set_title(f"{prior} prior", fontsize=8, color=INK)
            ax.text(
                0.02,
                0.96,
                cal,
                transform=ax.transAxes,
                fontsize=6.5,
                color=INK,
                va="top",
            )
    for ax in axes[-1]:
        ax.set_xlabel("scaled rank", fontsize=7.5, color=INK)
    axes[0, -1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{stem}_ecdf.pdf")
    plt.close(fig)


def write_tex(summary, quantities, fig_dir, stem):
    """One row per cell: rejected quantities, coverage and diagnostics."""
    lines = [
        "% Generated by scripts/sbc_summary.py; do not edit by hand.",
        r"\begin{tabular}{llcp{4.2cm}rrr}",
        r"\toprule",
        r"prior & calendar & rejected & quantities rejected & 90\% cov."
        r" & div.\ \% & ESS \\",
        r"\midrule",
    ]
    for r in summary.itertuples():
        failed = [q for q in quantities if not getattr(r, f"ecdf_{q}")]
        # \allowbreak after each underscore lets long names wrap in the column
        names = ", ".join(
            r"\texttt{" + q.replace("_", r"\_\allowbreak{}") + "}" for q in failed
        )
        lines.append(
            f"{r.prior} & {r.calendar} & {len(failed)}/{len(quantities)}"
            f" & {names or '--'} & {r.cover90:.2f}"
            f" & {100 * r.divergent_share:.0f} & {r.median_min_ess:.0f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (fig_dir / f"{stem}_table.tex").write_text("\n".join(lines), encoding="utf-8")


def write_numbers(summary, quantities, table, max_rank, fig_dir, stem, prefix):
    tests = summary[[f"ecdf_{q}" for q in quantities]].to_numpy()
    macros = {
        f"{prefix}Replications": str(int(summary.n.min())),
        f"{prefix}MaxRank": str(max_rank),
        f"{prefix}Cells": str(len(summary)),
        f"{prefix}Tests": str(tests.size),
        f"{prefix}Failed": str(int((~tests).sum())),
        f"{prefix}Fits": str(len(table)),
        f"{prefix}MedianSeconds": f"{table.seconds.median():.1f}",
        f"{prefix}DivergentShare": f"{100 * np.mean(table.divergences > 0):.0f}",
        f"{prefix}Cover": f"{np.mean(summary.cover90):.2f}",
    }
    # How far simulated data are from what the library's default scaling
    # would produce (1 for the maximum, 0 and 1 for mean and sd).
    if "data_scale_ratio" in table:
        macros[f"{prefix}MedianScaleRatio"] = f"{table.data_scale_ratio.median():.1f}"
    if "kpi_scaled_sd" in table:
        macros[f"{prefix}MedianKpiSd"] = f"{table.kpi_scaled_sd.median():.1f}"
    lines = ["% Generated by scripts/sbc_summary.py; do not edit by hand."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (fig_dir / f"{stem}_numbers.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main(shards_dir, out_dir, fig_dir, stem, prefix, headline):
    table, meta = load(shards_dir)
    max_rank = int(meta["extra"]["max_rank"])
    quantities = [
        c.removeprefix("rank_") for c in table.columns if c.startswith("rank_")
    ]
    summary = summarise(table, max_rank, quantities, headline)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "ranks.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    plot(table, max_rank, fig_dir, stem, headline)
    write_tex(summary, quantities, fig_dir, stem)
    write_numbers(summary, quantities, table, max_rank, fig_dir, stem, prefix)
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--shards", type=Path, default=ROOT / "results/sbc_numpyro/shards"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/sbc_numpyro")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument("--stem", default="sbc_numpyro")
    parser.add_argument("--prefix", default="SbcNumpyro")
    parser.add_argument(
        "--headline",
        default="g_m",
        help="test quantity shown in the figure and used for coverage",
    )
    args = parser.parse_args()
    main(args.shards, args.out, args.figures, args.stem, args.prefix, args.headline)
