"""Several channels: correlated spend and joint optimal calendars.

(a) Variance inflation of each long-run ROAS when historical spends are
correlated, from the asymptotic information with a common AR(1) spectrum and
constant coherence rho, for equal and unequal carryover.
(b) Joint calendars of fixed spend variance per channel over T weeks with
trend and Fourier nuisance: channels at the same frequency (phases spread),
sinusoids at distinct frequencies in the two possible orders, and the joint
optimum of sum_c log Var(g_c) found by projected gradient with JAX.

    python scripts/multichannel.py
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
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402
from mmm_design.multichannel import (  # noqa: E402
    asymptotic_information,
    correlation_inflation,
    roas_variances,
)

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
STYLES = ["-", "--", "-.", ":"]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"


def correlation_table(cfg):
    c = cfg["correlation"]
    omegas = np.linspace(-np.pi, np.pi, c["n_omega"], endpoint=False)
    f = 1 / (2 * np.pi) / np.abs(1 - c["spend_ar"] * np.exp(-1j * omegas)) ** 2
    rows = []
    for alphas in c["carryover_pairs"]:
        base = None
        for rho in c["rhos"]:
            corr = np.array([[1.0, rho], [rho, 1.0]])
            info = asymptotic_information(
                omegas, f[:, None, None] * corr, alphas, c["thetas"]
            )
            var = roas_variances(info, alphas, c["thetas"])
            if base is None:
                base = var
            for k, a in enumerate(alphas):
                rows.append(
                    {
                        "alphas": "/".join(f"{x:g}" for x in alphas),
                        "channel_alpha": a,
                        "rho": rho,
                        "inflation": var[k] / base[k],
                        "equal_carryover_formula": correlation_inflation(rho),
                    }
                )
    return pd.DataFrame(rows)


class Joint:
    """T * Var(g_c) for every channel, for calendars U of shape (C, T)."""

    def __init__(self, n_weeks, alphas, nuisance):
        lag = np.subtract.outer(np.arange(n_weeks), np.arange(n_weeks))
        self.mats = []
        for a in alphas:
            filt = np.where(lag >= 0, a ** np.clip(lag, 0, None), 0.0)
            deriv = np.where(
                lag >= 1, np.clip(lag, 1, None) * a ** np.clip(lag - 1, 0, None), 0.0
            )
            self.mats.append((jnp.asarray(filt), jnp.asarray(deriv)))
        self.q = jnp.asarray(np.linalg.qr(nuisance)[0])
        self.cs = [jnp.array([1 / (1 - a), 1 / (1 - a) ** 2]) for a in alphas]
        self.n = n_weeks
        self.variances = jax.jit(self._variances)
        log_sum = jax.jit(lambda u: jnp.sum(jnp.log(self._variances(u))))
        self.log_sum = log_sum
        self.grad = jax.jit(jax.grad(lambda u: jnp.sum(jnp.log(self._variances(u)))))

    def _variances(self, u):
        cols = []
        for (filt, deriv), u_c in zip(self.mats, u, strict=True):
            cols += [filt @ u_c, deriv @ u_c]
        w = jnp.stack(cols, axis=1)
        w = w - self.q @ (self.q.T @ w)
        inv = jnp.linalg.inv(w.T @ w)
        return self.n * jnp.stack(
            [
                c @ inv[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] @ c
                for k, c in enumerate(self.cs)
            ]
        )


def normalise(u):
    u = u - u.mean(axis=1, keepdims=True)
    return u / np.sqrt(np.mean(u**2, axis=1, keepdims=True))


def descend(model, u, iterations):
    f, step = float(model.log_sum(jnp.asarray(u))), 0.3
    for _ in range(iterations):
        g = np.array(model.grad(jnp.asarray(u)))
        scale = np.abs(g).max()
        if not np.isfinite(scale) or scale == 0:
            break
        for _ in range(25):
            cand = normalise(u - step * g / scale)
            fc = float(model.log_sum(jnp.asarray(cand)))
            if fc < f:
                u, f, step = cand, fc, step * 1.2
                break
            step *= 0.5
        else:
            break
    return u, f


def optimum(model, n_channels, n_weeks, rng, cfg):
    best_f, best_u = np.inf, None
    for _ in range(cfg["restarts"]):
        u, f = descend(
            model, normalise(rng.normal(size=(n_channels, n_weeks))), cfg["iterations"]
        )
        if f < best_f:
            best_f, best_u = f, u
    return best_u


def dominant_period(u):
    power = np.abs(np.fft.rfft(u - u.mean())) ** 2
    return len(u) / (int(np.argmax(power[1:])) + 1)


def design_table(cfg, rng):
    d = cfg["design"]
    n = d["n_weeks"]
    z = nuisance_matrix(n, d["nuisance"]["trend"], d["nuisance"]["n_fourier"])
    t = np.arange(n)
    rows, shapes = [], {}
    single_cache = {}
    for alphas in d["carryover_sets"]:
        n_ch = len(alphas)
        for a in alphas:
            if a not in single_cache:
                single = Joint(n, [a], z)
                u = optimum(single, 1, n, rng, d)
                single_cache[a] = float(single.variances(jnp.asarray(u))[0])
        base = np.array([single_cache[a] for a in alphas])
        model = Joint(n, alphas, z)

        def efficiency(u, base=base, model=model):
            return base / np.asarray(model.variances(jnp.asarray(u)))

        label = "/".join(f"{a:g}" for a in alphas)
        same = normalise(
            np.stack(
                [np.cos(2 * np.pi * t / n + k * np.pi / n_ch) for k in range(n_ch)]
            )
        )
        rows.append(
            {
                "alphas": label,
                "design": "same frequency, phases spread",
                **{f"eff_{k}": e for k, e in enumerate(efficiency(same))},
            }
        )
        periods = [n / (2 * k + 1) for k in range(n_ch)]
        order = np.argsort(alphas)[::-1]  # largest carryover first
        for name, perm in [
            ("distinct, slowest to largest carryover", order),
            ("distinct, slowest to smallest carryover", order[::-1]),
        ]:
            u = np.zeros((n_ch, n))
            for rank, ch in enumerate(perm):
                u[ch] = np.cos(2 * np.pi * t / periods[rank])
            rows.append(
                {
                    "alphas": label,
                    "design": name,
                    **{f"eff_{k}": e for k, e in enumerate(efficiency(normalise(u)))},
                }
            )
        u_opt = optimum(model, n_ch, n, rng, d)
        eff = efficiency(u_opt)
        periods_opt = np.array([dominant_period(x) for x in u_opt])
        by_alpha = periods_opt[np.argsort(alphas)]
        rows.append(
            {
                "alphas": label,
                "design": "joint optimum",
                **{f"eff_{k}": e for k, e in enumerate(eff)},
                "dominant_periods": " / ".join(f"{p:.0f}" for p in periods_opt),
                # None when carryovers tie, otherwise whether the slowest
                # variation goes to the largest carryover
                "slowest_to_largest_carryover": (
                    bool(np.all(np.diff(by_alpha) > 0))
                    if len(set(alphas)) == n_ch
                    else None
                ),
            }
        )
        shapes[label] = u_opt
    table = pd.DataFrame(rows)
    effs = table[[c for c in table.columns if c.startswith("eff_")]]
    table["product_efficiency"] = np.exp(np.log(effs).sum(axis=1, skipna=True))
    return table, shapes


def plot(corr, shapes, cfg, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    k = 0
    for label, sub in corr.groupby(["alphas", "channel_alpha"], sort=False):
        ax.plot(
            sub.rho,
            sub.inflation,
            color=SERIES[k % 4],
            ls=STYLES[k % 4],
            lw=1.5,
            marker="o",
            ms=3,
            label=f"alphas {label[0]}, channel alpha {label[1]:g}",
        )
        k += 1
    rho = np.linspace(0, 0.95, 100)
    ax.plot(rho, correlation_inflation(rho), color=INK, lw=0.8, label="1 / (1 - rho^2)")
    ax.set_yscale("log")
    ax.set_xlabel("coherence of historical spend, rho", fontsize=8, color=INK)
    ax.set_ylabel("variance inflation of g_c (log scale)", fontsize=8, color=INK)
    ax.legend(fontsize=7, frameon=False)
    label = max(shapes, key=lambda s: len(s.split("/")))
    u = shapes[label]
    alphas = label.split("/")
    ax = axes[1]
    for k, row in enumerate(u):
        ax.plot(
            row,
            color=SERIES[k],
            ls=STYLES[k],
            lw=1.5,
            label=f"channel alpha {alphas[k]}",
        )
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("week", fontsize=8, color=INK)
    ax.set_ylabel("spend deviation (unit variance)", fontsize=8, color=INK)
    ax.legend(
        fontsize=7, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)
    )
    for ax in axes:
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK)
    fig.tight_layout()
    fig.savefig(fig_dir / "multichannel.pdf")
    plt.close(fig)


def write_outputs_tex(corr, design, fig_dir):
    lines = [
        "% Generated by scripts/multichannel.py; do not edit by hand.",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"$\alpha_c$ & calendar & \multicolumn{3}{c}{efficiency by channel}"
        r" & product \\",
        r"\midrule",
    ]
    for _, r in design.iterrows():
        effs = [r.get(f"eff_{k}") for k in range(3)]
        cells = " & ".join("" if pd.isna(e) else f"{e:.3f}" for e in effs)
        lines.append(
            f"{r.alphas} & {r.design} & {cells} & {r.product_efficiency:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (fig_dir / "multichannel_table.tex").write_text("\n".join(lines), encoding="utf-8")

    unequal = corr[(corr.alphas == "0.3/0.7") & (corr.rho == 0.9)]
    same = design[design.design == "same frequency, phases spread"]
    worst_same = (
        same[[c for c in same.columns if c.startswith("eff_")]].max(axis=1).max()
    )
    macros = [
        "% Generated by scripts/multichannel.py; do not edit by hand.",
        rf"\newcommand{{\McInflationEqual}}{{{correlation_inflation(0.9):.1f}}}",
        rf"\newcommand{{\McInflationLow}}{{{unequal.inflation.min():.1f}}}",
        rf"\newcommand{{\McInflationHigh}}{{{unequal.inflation.max():.1f}}}",
        rf"\newcommand{{\McSameFrequencyEff}}{{{worst_same:.2f}}}",
        "",
    ]
    (fig_dir / "multichannel_numbers.tex").write_text(
        "\n".join(macros), encoding="utf-8"
    )


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["seed"])
    with Timer() as timer:
        corr = correlation_table(cfg)
        design, shapes = design_table(cfg, rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    corr.to_csv(out_dir / "correlation_inflation.csv", index=False)
    design.to_csv(out_dir / "joint_designs.csv", index=False)
    for label, u in shapes.items():
        pd.DataFrame(u.T, columns=label.split("/")).to_csv(
            out_dir / f"joint_optimum_{label.replace('/', '_')}.csv", index_label="week"
        )
    plot(corr, shapes, cfg, fig_dir)
    write_outputs_tex(corr, design, fig_dir)
    write_meta(
        out_dir / "multichannel.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    pd.set_option("display.width", 200)
    print(corr.round(3).to_string())
    print(design.round(3).to_string())
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/multichannel.yaml"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/multichannel")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
