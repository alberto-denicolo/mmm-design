"""Lift tests against demand-driven spend: residual bias against test length.

Linear regime of the reference model: y = Z gamma + theta A(alpha) + d + eps,
with an unobserved AR(1) demand shock d that also moves spend,
x = x_bar + planned + response * d, with a pro-cyclical (response > 0) or
counter-cyclical (response < 0) budget. The MMM estimate of the long-run ROAS
g = theta / (1 - alpha) by profile least squares (alpha on a grid, theta by
least squares, nuisance projected out) is biased by d. A lift test of D weeks
with extra spend Delta measures the incremental sales inside its window,
g Delta D pi(alpha, D) plus noise; the lift ROI is combined with the MMM
estimate by precision weighting, as a Gaussian prior or likelihood would.
The lift ROI is used as is, divided by Meridian's capture proportion (its
default duration adjustment), or divided by the exact capture fraction of a
constant-spend test with alpha from the MMM fit or the true alpha.
Bias is reported as a median: when spend moves against demand, some fits put
alpha at the edge of (0, 1) and the mean of g_hat is dominated by them.

    python scripts/lift_tests.py
"""

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mmm_design.finite import nuisance_matrix  # noqa: E402
from mmm_design.lift import capture_step, meridian_capture  # noqa: E402
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
STYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"
VARIANTS = {
    "none": "lift ROI as measured",
    "meridian": "Meridian's duration adjustment",
    "exact_fit": "exact capture, alpha from the MMM",
    "exact_true": "exact capture, true alpha",
}


def ar1(rng, n, phi, sd, size):
    """Stationary AR(1) paths with marginal sd ``sd``, shape (size, n)."""
    out = np.empty((size, n))
    out[:, 0] = sd * rng.normal(size=size)
    innov = sd * np.sqrt(1 - phi**2)
    for t in range(1, n):
        out[:, t] = phi * out[:, t - 1] + innov * rng.normal(size=size)
    return out


def adstock(x, alpha, x_bar):
    """Adstock of each row of x for each alpha: shape (len(alpha), rows, n)."""
    alpha = np.asarray(alpha)[:, None]
    level = np.broadcast_to(x_bar / (1 - alpha), (len(alpha), x.shape[0])).copy()
    out = np.empty((len(alpha), *x.shape))
    for t in range(x.shape[1]):
        level = alpha * level + x[None, :, t]
        out[:, :, t] = level
    return out


def mmm_estimates(cfg, alpha, response, rng):
    """Profile least-squares estimates (g, alpha) on simulated data sets."""
    n, r = cfg["n_weeks"], cfg["replications"]
    z = nuisance_matrix(n, cfg["nuisance"]["trend"], cfg["nuisance"]["n_fourier"])
    q = np.linalg.qr(z)[0]
    s = cfg["spend"]
    demand = ar1(rng, n, cfg["demand"]["ar"], cfg["demand"]["sd"], r)
    planned = ar1(rng, n, s["planned_ar"], s["planned_sd"], r)
    x = cfg["x_bar"] + planned + response * demand
    theta = cfg["roas"] * (1 - alpha)
    true_adstock = adstock(x, [alpha], cfg["x_bar"])[0]
    y = (
        z @ np.asarray(cfg["gamma"])
        + theta * true_adstock
        + demand
        + cfg["noise_sd"] * rng.normal(size=(r, n))
    )
    grid = np.linspace(0, 1, cfg["alpha_grid"] + 2)[1:-1]
    y_res = y - (y @ q) @ q.T
    best = np.full(r, np.inf)
    g_hat = np.empty(r)
    a_hat = np.empty(r)
    for chunk in np.array_split(grid, 16):
        a = adstock(x, chunk, cfg["x_bar"])
        a_res = a - np.einsum("krn,nm->krm", a, q) @ q.T
        th = np.einsum("krn,rn->kr", a_res, y_res) / np.einsum(
            "krn,krn->kr", a_res, a_res
        )
        sse = np.einsum("rn,rn->r", y_res, y_res) - th * np.einsum(
            "krn,rn->kr", a_res, y_res
        )
        k = np.argmin(sse, axis=0)
        improve = sse[k, np.arange(r)] < best
        best[improve] = sse[k, np.arange(r)][improve]
        a_hat[improve] = chunk[k][improve]
        g_hat[improve] = (th[k, np.arange(r)] / (1 - chunk[k]))[improve]
    return g_hat, a_hat


def combine(cfg, alpha, response, g_hat, a_hat, rng):
    """Residual bias of the combined estimate for each duration and variant."""
    g = cfg["roas"]
    lift = cfg["lift"]
    delta, sd, cool = lift["extra_spend"], lift["weekly_sd"], lift["cooldown"]
    # robust spread: a few fits with alpha near 1 give very large g_hat
    q25, q75 = np.quantile(g_hat, [0.25, 0.75])
    v_mmm = ((q75 - q25) / 1.349) ** 2
    b_mmm = g_hat.mean() - g
    rows = []
    for d in lift["durations"]:
        # lift ROI: incremental sales in the window / extra spend
        roi = g * capture_step(alpha, d, cool) + sd * np.sqrt(d) / (
            delta * d
        ) * rng.normal(size=len(g_hat))
        v_roi = sd**2 / (delta**2 * d)
        p_m = meridian_capture(d, **cfg["meridian"])
        estimates = {
            "none": (roi, np.full_like(roi, v_roi)),
            # Meridian scales the mean by 1/p and inflates the sd by sqrt(1 + (1-p)/p)
            "meridian": (roi / p_m, np.full_like(roi, v_roi * (1 + (1 - p_m) / p_m))),
            "exact_fit": (
                roi / capture_step(a_hat, d, cool),
                v_roi / capture_step(a_hat, d, cool) ** 2,
            ),
            "exact_true": (
                roi / capture_step(alpha, d, cool),
                np.full_like(roi, v_roi / capture_step(alpha, d, cool) ** 2),
            ),
        }
        pi = float(capture_step(alpha, d, cool))
        # expected lift estimate over g for each variant
        scale = {
            "none": pi,
            "meridian": pi / p_m,
            "exact_fit": np.nan,
            "exact_true": 1.0,
        }
        for name, (est, var) in estimates.items():
            w = (1 / var) / (1 / var + 1 / v_mmm)
            combined = w * est + (1 - w) * g_hat
            # bias formula when the weight is fixed: w (c - 1) g + (1 - w) b
            w0 = float(np.mean(w))
            predicted = (w0 * (scale[name] - 1) * g + (1 - w0) * b_mmm) / g
            rows.append(
                {
                    "response": response,
                    "alpha": alpha,
                    "duration": d,
                    "variant": name,
                    "lift_bias": float(est.mean() / g - 1),
                    "combined_bias": float(combined.mean() / g - 1),
                    "combined_median_bias": float(np.median(combined) / g - 1),
                    "predicted_bias": float(predicted),
                    "combined_rmse": float(np.sqrt(np.mean((combined / g - 1) ** 2))),
                    "lift_weight": float(np.mean(w)),
                }
            )
    return rows


def plot(table, mmm, fig_dir):
    alphas = sorted(table.alpha.unique())
    responses = sorted(table.response.unique(), reverse=True)
    fig, axes = plt.subplots(
        len(responses), len(alphas), figsize=(7.4, 5.2), sharex=True, sharey="row"
    )
    for row, response in enumerate(responses):
        for ax, alpha in zip(axes[row], alphas, strict=True):
            for i, (name, label) in enumerate(VARIANTS.items()):
                sub = table[
                    (table.response == response)
                    & (table.alpha == alpha)
                    & (table.variant == name)
                ]
                ax.plot(
                    sub.duration,
                    100 * sub.combined_median_bias,
                    color=SERIES[i],
                    ls=STYLES[i],
                    marker=MARKERS[i],
                    ms=3.5,
                    lw=1.3,
                    label=label,
                )
            ax.axhline(
                100 * mmm.loc[(response, alpha), "median_bias"],
                color=MUTED,
                lw=1.0,
                ls="--",
                label="MMM alone",
            )
            ax.axhline(0, color=INK, lw=0.6)
            kind = "pro-cyclical" if response > 0 else "counter-cyclical"
            ax.set_title(rf"{kind} spend, $\alpha = {alpha:g}$", fontsize=8, color=INK)
            ax.grid(True, color=GRID, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=7, colors=INK)
            ax.set_xticks([1, 4, 8, 12, 16])
        axes[row, 0].set_ylabel("median bias, combined ROAS (%)", fontsize=8, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("lift test length (weeks)", fontsize=8, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(fig_dir / "lift_residual_bias.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    d = np.arange(1, 17)
    for i, alpha in enumerate(alphas):
        ax.plot(
            d,
            capture_step(alpha, d),
            color=SERIES[i],
            ls=STYLES[i],
            marker=MARKERS[i],
            ms=3,
            lw=1.3,
            label=rf"constant-spend test, $\alpha={alpha:g}$",
        )
    ax.plot(
        d,
        [meridian_capture(int(k)) for k in d],
        color=INK,
        lw=1.2,
        ls="-",
        label="Meridian's capture proportion (default)",
    )
    ax.set_xlabel("lift test length (weeks)", fontsize=8, color=INK)
    ax.set_ylabel("share of the effect inside the window", fontsize=8, color=INK)
    ax.set_ylim(0, 1.05)
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "lift_capture.pdf")
    plt.close(fig)


def write_numbers(table, mmm, cfg, fig_dir):
    def cell(response, alpha, d, variant, col):
        r = table[
            (table.response == response)
            & (table.alpha == alpha)
            & (table.duration == d)
            & (table.variant == variant)
        ]
        return float(r[col].iloc[0])

    def pct(value):
        return f"{100 * value:.0f}".replace("-", r"\ensuremath{-}")

    macros = {"LiftReplications": str(cfg["replications"])}
    macros["LiftMerCapFour"] = f"{meridian_capture(4):.2f}"
    for alpha, tag in ((0.3, "Low"), (0.5, "Mid"), (0.7, "High")):
        macros[f"LiftCapFour{tag}"] = f"{float(capture_step(alpha, 4)):.2f}"
        macros[f"LiftMerResidFour{tag}"] = pct(
            float(capture_step(alpha, 4)) / meridian_capture(4) - 1
        )
        for response, rtag in ((0.3, "Pro"), (-0.3, "Counter")):
            macros[f"LiftMmmBias{rtag}{tag}"] = pct(
                mmm.loc[(response, alpha), "median_bias"]
            )
            macros[f"LiftBound{rtag}{tag}"] = (
                f"{100 * mmm.loc[(response, alpha), 'alpha_hat_at_bound']:.0f}"
            )
            for variant, vtag in (
                ("none", "None"),
                ("meridian", "Meridian"),
                ("exact_fit", "Fit"),
                ("exact_true", "True"),
            ):
                for d, dtag in ((4, "Four"), (16, "Sixteen")):
                    value = 100 * cell(
                        response, alpha, d, variant, "combined_median_bias"
                    )
                    macros[f"LiftBias{dtag}{vtag}{rtag}{tag}"] = f"{value:.0f}"
    lines = ["% Generated by scripts/lift_tests.py; do not edit by hand."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (fig_dir / "lift_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["seed"])
    rows, mmm_rows = [], []
    with Timer() as timer:
        for response, alpha in itertools.product(
            cfg["spend"]["responses"], cfg["alphas"]
        ):
            g_hat, a_hat = mmm_estimates(cfg, alpha, response, rng)
            mmm_rows.append(
                {
                    "response": response,
                    "alpha": alpha,
                    "bias": float(g_hat.mean() / cfg["roas"] - 1),
                    "median_bias": float(np.median(g_hat) / cfg["roas"] - 1),
                    "alpha_hat_at_bound": float(
                        np.mean((a_hat < 0.01) | (a_hat > 0.95))
                    ),
                    "sd": float(g_hat.std() / cfg["roas"]),
                    "alpha_hat_mean": float(a_hat.mean()),
                }
            )
            rows += combine(cfg, alpha, response, g_hat, a_hat, rng)
    table = pd.DataFrame(rows)
    mmm = pd.DataFrame(mmm_rows).set_index(["response", "alpha"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "lift_tests.csv", index=False)
    mmm.to_csv(out_dir / "mmm_bias.csv")
    plot(table, mmm, fig_dir)
    write_numbers(table, mmm, cfg, fig_dir)
    write_meta(
        out_dir / "lift_tests.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    pd.set_option("display.width", 200)
    print(mmm.round(3))
    print(
        table.pivot_table(
            index=["alpha", "duration"],
            columns="variant",
            values="combined_median_bias",
        ).round(3)
    )
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lift_tests.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results/lift_tests")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
