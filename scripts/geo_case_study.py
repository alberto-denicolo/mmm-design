"""Geo case study: where to put a heavy-up budget, on Meridian's geo sample data
and on a simulated benchmark with 50 regions.

For every region the noise of weekly revenue is estimated from its history
(least squares on trend, Fourier terms, controls and the spend of all
channels), and the information a heavy-up of amplitude delta gives about the
log effect of the region is delta^2 / v_g, with v_g from the adstock path of
the test (``mmm_design.geo``). The spread tau of the log region effects, the
marginal ROI and its current uncertainty come from Meridian's posterior
(``scripts/geo_case_fit.py``). Three designs share the budget: the best one
under the conjugate theory, the same percentage heavy-up in every region, and
a GeoX-like design that treats a random half of the regions, stratified by
size, with the same percentage heavy-up. For the benchmark the posterior
standard deviation of the log marginal ROAS is also computed by Laplace in the
hierarchical Hill model (``mmm_design.geo_model``).

    python scripts/geo_case_study.py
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
from mmm_design.geo import allocate_linear, precision_gain  # noqa: E402
from mmm_design.geo_model import log_posterior_variances  # noqa: E402
from mmm_design.identifiability import nuisance_basis  # noqa: E402
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"
DESIGNS = {
    "best": "best (conjugate theory)",
    "proportional": "same % in every region",
    "geox": "GeoX-like: random half, same %",
}


def unit_response(n_hist, weeks, cooldown, alpha, trend, n_fourier):
    """Adstock path of one unit of extra weekly spend, off the nuisance space.

    The series is the history followed by the test and its cooldown; the
    nuisance terms span the whole series, so the history pins them down.
    """
    n = n_hist + weeks + cooldown
    window = np.zeros(n)
    window[n_hist : n_hist + weeks] = 1.0
    a = np.zeros(n)
    for t in range(n):
        a[t] = (alpha * a[t - 1] if t else 0.0) + window[t]
    q = nuisance_basis(n, None, trend, n_fourier)
    return a - q @ (q.T @ a)


def region_noise(frame, cfg):
    """Weekly revenue sd per region after trend, seasonality, controls and spend."""
    d = cfg["data"]
    out = {}
    for geo, g in frame.groupby("geo", sort=False):
        y = (g[d["kpi"]] * g[d["revenue_per_kpi"]]).to_numpy()
        spend = g[[f"{c}_spend" for c in d["channels"]]].to_numpy()
        lagged = np.vstack([spend[:1], spend[:-1]])
        regressors = np.column_stack([g[d["controls"]].to_numpy(), spend, lagged])
        q = nuisance_basis(
            len(y), regressors, True, cfg["design"]["nuisance"]["n_fourier"]
        )
        resid = y - q @ (q.T @ y)
        out[geo] = float(np.sqrt(resid @ resid / (len(y) - q.shape[1])))
    return out


def geox_like(x_bar, share, budget, upper, rng, n_strata=4):
    """Treat a random half of each size stratum with the same % heavy-up."""
    order = np.argsort(x_bar)
    treated = np.zeros(len(x_bar), dtype=bool)
    for stratum in np.array_split(order, n_strata):
        pick = rng.choice(stratum, size=int(round(share * len(stratum))), replace=False)
        treated[pick] = True
    delta = np.where(treated, x_bar, 0.0)
    delta = np.minimum(delta * budget / delta.sum(), upper)
    return delta * budget / delta.sum()


def compare(x_bar, v, tau, prior_sd, budget, upper, cfg, rng):
    """Precision gain and posterior sd for the three designs."""
    best, value, bound = allocate_linear(budget, tau, v, np.ones_like(v), upper=upper)
    prop = np.minimum(x_bar * budget / x_bar.sum(), upper)
    geox = [
        precision_gain(geox_like(x_bar, cfg["geox_share"], budget, upper, rng), tau, v)
        for _ in range(cfg["geox_draws"])
    ]
    # a region counts as treated if its spend rises by at least 1%
    treated = {
        "best": int(np.sum(best > 0.01 * x_bar)),
        "proportional": int(np.sum(prop > 0.01 * x_bar)),
        "geox": int(round(cfg["geox_share"] * len(v))),
    }
    gains = {
        "best": value,
        "proportional": precision_gain(prop, tau, v),
        "geox": float(np.mean(geox)),
    }
    rows = []
    for name, gain in gains.items():
        rows.append(
            {
                "design": name,
                "gain": gain,
                "bound": bound,
                "post_sd": 1 / np.sqrt(1 / prior_sd**2 + gain),
                "sd_ratio": (1 / np.sqrt(1 / prior_sd**2 + gain)) / prior_sd,
                "regions": treated[name],
            }
        )
    return rows, best


def meridian_case(cfg, fit, rng):
    d, des = cfg["data"], cfg["design"]
    frame = pd.read_csv(ROOT / d["file"])
    noise = region_noise(frame, cfg)
    geos = list(noise)
    n_hist = frame.time.nunique()
    rows, allocations = [], {}
    for ch in d["channels"]:
        f = fit[fit.channel == ch].iloc[0]
        x_bar = (
            frame.groupby("geo", sort=False)[f"{ch}_spend"].mean().loc[geos].to_numpy()
        )
        a = unit_response(
            n_hist,
            des["weeks"],
            des["cooldown"],
            f.alpha_q50,
            des["nuisance"]["trend"],
            des["nuisance"]["n_fourier"],
        )
        theta = f.mroi_q50 * (1 - f.alpha_q50)  # weekly effect of one unit of spend
        v = np.array([noise[g] for g in geos]) ** 2 / (theta**2 * (a @ a))
        upper = des["max_increase"] * x_bar
        for share in des["budget_share"]:
            budget = share * x_bar.sum()
            for tau_name in ("eta_q10", "eta_q50", "eta_q90"):
                tau = float(f[tau_name])
                out, best = compare(
                    x_bar, v, tau, f.log_mroi_sd, budget, upper, des, rng
                )
                for r in out:
                    r.update(
                        {
                            "case": "Meridian",
                            "channel": ch,
                            "budget_share": share,
                            "tau_quantile": tau_name,
                            "tau": tau,
                            "mroi": f.mroi_q50,
                            "prior_sd": f.log_mroi_sd,
                            "spend": budget * des["weeks"],
                            "expected_net_cost": budget
                            * des["weeks"]
                            * (1 - f.mroi_q50),
                        }
                    )
                rows += out
                if tau_name == "eta_q50" and share == des["figure_share"]:
                    allocations[ch] = (x_bar, best / x_bar)
    return rows, allocations


def benchmark_case(cfg, rng):
    b, des = cfg["benchmark"], cfg["design"]
    n = b["n_regions"]
    sizes = np.exp(b["size_log_sd"] * rng.normal(size=n))
    sizes /= np.median(sizes)
    x_bar = b["x_bar"] * sizes
    sigmas = b["noise_sd"] * sizes ** b["noise_size_power"]
    a = unit_response(
        b["n_hist"],
        des["weeks"],
        des["cooldown"],
        b["alpha"],
        des["nuisance"]["trend"],
        des["nuisance"]["n_fourier"],
    )
    theta = b["mroi"] * (1 - b["alpha"])
    v = sigmas**2 / (theta**2 * (a @ a))
    upper = des["max_increase"] * x_bar
    rows, designs = [], {}
    for tau in b["taus"]:
        budget = b["budget_share"] * x_bar.sum()
        out, best = compare(x_bar, v, tau, b["prior_sd"], budget, upper, des, rng)
        for r in out:
            r.update(
                {
                    "case": "benchmark",
                    "channel": "",
                    "budget_share": b["budget_share"],
                    "tau_quantile": "",
                    "tau": tau,
                    "mroi": b["mroi"],
                    "prior_sd": b["prior_sd"],
                    "spend": budget * des["weeks"],
                    "expected_net_cost": budget * des["weeks"] * (1 - b["mroi"]),
                }
            )
        rows += out
        designs[tau] = {
            "best": best,
            "proportional": np.minimum(x_bar * budget / x_bar.sum(), upper),
            "geox": geox_like(x_bar, des["geox_share"], budget, upper, rng),
        }
    return rows, designs, sizes, sigmas


def hill_check(cfg, designs, sizes, sigmas):
    """Laplace posterior sd of the log marginal ROAS in the hierarchical Hill model."""
    b, des = cfg["benchmark"], cfg["design"]
    n = len(sizes)
    t = b["n_hist"] + des["weeks"] + des["cooldown"]
    window = np.zeros(t)
    window[b["n_hist"] : b["n_hist"] + des["weeks"]] = 1.0
    q = jnp.asarray(
        nuisance_basis(t, None, des["nuisance"]["trend"], des["nuisance"]["n_fourier"])
    )
    key = jax.random.PRNGKey(cfg["seed"])
    k_phi, k_z, k_noise = jax.random.split(key, 3)
    zs = jax.random.normal(k_z, (b["hill_draws"], n))
    keys = jax.random.split(k_noise, b["hill_draws"])
    rows = []
    for prior_name, p in b["hill_priors"].items():
        prior = Prior.from_moments(
            p["alpha"]["mean"],
            p["alpha"]["sd"],
            (p["shape"]["median"], p["shape"]["log_sd"]),
            (p["ratio"]["median"], p["ratio"]["log_sd"]),
            (p["contribution"]["median"], p["contribution"]["log_sd"]),
        )
        thetas = jnp.concatenate([prior.sample_phi(k_phi, b["hill_draws"]), zs], axis=1)

        @jax.jit
        def criterion(spend, tau, prior=prior, thetas=thetas):
            return jax.vmap(
                lambda th, k: log_posterior_variances(
                    th,
                    k,
                    spend,
                    b["x_bar"],
                    jnp.asarray(sizes),
                    tau,
                    q,
                    jnp.asarray(sigmas),
                    prior,
                )
            )(thetas, keys)

        for tau, by_design in designs.items():
            for name, delta in by_design.items():
                spend = b["x_bar"] * sizes[:, None] + delta[:, None] * window[None, :]
                vals = np.asarray(criterion(jnp.asarray(spend), jnp.asarray(tau)))
                rows.append(
                    {
                        "prior": prior_name,
                        "tau": tau,
                        "design": name,
                        "log_var_roas": float(np.mean(vals[:, 1])),
                        "log_var_level": float(np.mean(vals[:, 0])),
                    }
                )
                print(f"Hill check {prior_name}, tau {tau}, {name}", flush=True)
    return pd.DataFrame(rows)


def plot_allocations(allocations, fig_dir):
    fig, axes = plt.subplots(1, len(allocations), figsize=(7.4, 2.4), sharey=True)
    for ax, (ch, (x_bar, pct)) in zip(
        np.atleast_1d(axes), allocations.items(), strict=True
    ):
        order = np.argsort(-x_bar)
        ax.bar(np.arange(len(order)), 100 * pct[order], color=SERIES[0], width=0.8)
        ax.set_title(ch.replace("Channel", "channel "), fontsize=8, color=INK)
        ax.set_xlabel("regions, largest first", fontsize=7.5, color=INK)
        ax.set_xticks([])
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK)
    np.atleast_1d(axes)[0].set_ylabel("heavy-up, % of spend", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(fig_dir / "geo_case_allocations.pdf")
    plt.close(fig)


def plot_benchmark(table, hill, fig_dir):
    bench = table[table.case == "benchmark"]
    fig, axes = plt.subplots(
        1, 1 + hill.prior.nunique(), figsize=(7.4, 2.7), sharey=False
    )
    taus = sorted(bench.tau.unique())
    width = 0.26
    for i, name in enumerate(DESIGNS):
        sub = bench[bench.design == name].set_index("tau").loc[taus]
        axes[0].bar(
            np.arange(len(taus)) + (i - 1) * width,
            sub.sd_ratio,
            width,
            color=SERIES[i],
            label=DESIGNS[name],
        )
    axes[0].set_title("theory, effect level", fontsize=8, color=INK)
    axes[0].set_ylabel("posterior sd / current sd", fontsize=8, color=INK)
    for j, (prior, sub_h) in enumerate(hill.groupby("prior", sort=False), start=1):
        for i, name in enumerate(DESIGNS):
            sub = sub_h[sub_h.design == name].set_index("tau").loc[taus]
            base = sub_h[sub_h.design == "proportional"].set_index("tau").loc[taus]
            ratio = np.exp(0.5 * (sub.log_var_roas - base.log_var_roas))
            axes[j].bar(
                np.arange(len(taus)) + (i - 1) * width, ratio, width, color=SERIES[i]
            )
        axes[j].set_title(f"Hill model, mROAS, shape {prior}", fontsize=8, color=INK)
        axes[j].axhline(1, color=MUTED, lw=0.8)
        axes[j].set_ylabel("posterior sd / same-% design", fontsize=8, color=INK)
    for ax in axes:
        ax.set_xticks(np.arange(len(taus)))
        ax.set_xticklabels([rf"$\tau={t:g}$" for t in taus], fontsize=7)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(fig_dir / "geo_case_benchmark.pdf")
    plt.close(fig)


def write_tex(table, hill, cfg, fig_dir):
    share = cfg["design"]["figure_share"]
    m = table[
        (table.case == "Meridian")
        & (table.budget_share == share)
        & (table.tau_quantile == "eta_q50")
    ]
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"channel & $\tau$ & mROI & current sd & regions (best)"
        r" & \multicolumn{3}{c}{posterior sd / current sd} \\",
        r"\cmidrule(lr){6-8}",
        r" & & & & & best & same \% & GeoX-like \\",
        r"\midrule",
    ]
    for ch, sub in m.groupby("channel", sort=False):
        s = sub.set_index("design")
        cells = [
            ch.replace("Channel", "channel "),
            f"{s.tau.iloc[0]:.2f}",
            f"{s.mroi.iloc[0]:.2f}",
            f"{s.prior_sd.iloc[0]:.3f}",
            str(int(s.loc["best", "regions"])),
        ] + [f"{s.loc[d, 'sd_ratio']:.3f}" for d in DESIGNS]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (fig_dir / "geo_case_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    macros = {
        "GeoCaseShare": f"{100 * share:.0f}",
        "GeoCaseWeeks": str(cfg["design"]["weeks"]),
    }
    for ch, sub in m.groupby("channel", sort=False):
        tag = "ABCD"[cfg["data"]["channels"].index(ch)]
        s = sub.set_index("design")
        macros[f"GeoCaseRegions{tag}"] = str(int(s.loc["best", "regions"]))
        macros[f"GeoCaseTau{tag}"] = f"{s.tau.iloc[0]:.2f}"
        gain = s.loc["best", "gain"] / s.loc["proportional", "gain"]
        macros[f"GeoCaseGainVsProp{tag}"] = f"{gain:.1f}"
        gain = s.loc["best", "gain"] / s.loc["geox", "gain"]
        macros[f"GeoCaseGainVsGeox{tag}"] = f"{gain:.1f}"
        macros[f"GeoCaseEff{tag}"] = (
            f"{100 * s.loc['best', 'gain'] / s.loc['best', 'bound']:.0f}"
        )
    best_all = table[
        (table.case == "Meridian")
        & (table.design == "best")
        & (table.tau_quantile == "eta_q50")
    ]
    for share, tag in zip(sorted(best_all.budget_share.unique()), "ABC", strict=False):
        sub = best_all[best_all.budget_share == share]
        macros[f"GeoCaseBudget{tag}"] = f"{100 * share:.0f}"
        macros[f"GeoCaseRegionsMin{tag}"] = str(int(sub.regions.min()))
        macros[f"GeoCaseRegionsMax{tag}"] = str(int(sub.regions.max()))
        macros[f"GeoCaseSdCutMin{tag}"] = f"{100 * (1 - sub.sd_ratio.max()):.0f}"
        macros[f"GeoCaseSdCutMax{tag}"] = f"{100 * (1 - sub.sd_ratio.min()):.0f}"
    bench = table[table.case == "benchmark"]
    for i, (tau, sub) in enumerate(bench.groupby("tau")):
        tag = "ABC"[i]
        s = sub.set_index("design")
        macros[f"BenchTau{tag}"] = f"{tau:g}"
        macros[f"BenchRegions{tag}"] = str(int(s.loc["best", "regions"]))
        macros[f"BenchGainVsProp{tag}"] = (
            f"{s.loc['best', 'gain'] / s.loc['proportional', 'gain']:.1f}"
        )
        for prior, sub_h in hill[hill.tau == tau].groupby("prior"):
            h = sub_h.set_index("design").log_var_roas
            for name in ("best", "geox"):
                # reduction of the posterior sd against the same-% design, in per cent
                r = 100 * (1 - np.exp(0.5 * (h[name] - h["proportional"])))
                macros[f"BenchHill{name.capitalize()}{prior.capitalize()}{tag}"] = (
                    f"{r:.0f}"
                )
    lines = ["% Generated by scripts/geo_case_study.py; do not edit by hand."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (fig_dir / "geo_case_numbers.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["seed"])
    fit_path = out_dir / "meridian_fit.csv"
    if not fit_path.exists():
        raise SystemExit(f"{fit_path} not found: run scripts/geo_case_fit.py first")
    fit = pd.read_csv(fit_path)
    with Timer() as timer:
        rows, allocations = meridian_case(cfg, fit, rng)
        bench_rows, designs, sizes, sigmas = benchmark_case(cfg, rng)
        hill = hill_check(cfg, designs, sizes, sigmas)
    table = pd.DataFrame(rows + bench_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "geo_case_study.csv", index=False)
    hill.to_csv(out_dir / "geo_case_hill.csv", index=False)
    plot_allocations(allocations, fig_dir)
    plot_benchmark(table, hill, fig_dir)
    write_tex(table, hill, cfg, fig_dir)
    write_meta(
        out_dir / "geo_case_study.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    pd.set_option("display.width", 220)
    cols = [
        "case",
        "channel",
        "budget_share",
        "tau",
        "design",
        "regions",
        "gain",
        "bound",
        "sd_ratio",
    ]
    print(
        table[table.tau_quantile.isin(["eta_q50", ""])][cols]
        .round(4)
        .to_string(index=False)
    )
    print(hill.round(3).to_string(index=False))
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/geo_case.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results/geo_case")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
