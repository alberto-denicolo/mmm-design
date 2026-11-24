"""Exact finite-T variance of the long-run ROAS for spend calendars.

Compares, in the linear one-channel model with intercept, trend and Fourier
seasonality, (i) single sinusoids, (ii) generic calendars of fixed variance,
(iii) on/off calendars with a spend cap and a minimum flight length, and
(iv) generic calendars with the same cap and budget. Generic optima come from
projected gradient descent with gradients from JAX.

    python scripts/finite_calendars.py

Units: variances are reported as T * Var(g_hat) / sigma^2, times the spend
variance V for (i)-(ii) (comparable with Theorem one-point), and with spend
measured in units of its mean for (iii)-(iv).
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

from mmm_design.finite import nuisance_matrix, onoff_calendar  # noqa: E402
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402
from mmm_design.spectral import one_point_criterion  # noqa: E402

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]


class Criterion:
    """T * c' I(u)^{-1} c for one alpha and one nuisance matrix, batched and in JAX."""

    def __init__(self, n_weeks, alpha, theta, nuisance):
        lag = np.subtract.outer(np.arange(n_weeks), np.arange(n_weeks))
        causal = lag >= 0
        # A = L u and dA/dalpha = L' u, with L[t, s] = alpha^(t-s) for t >= s
        self.L = np.where(causal, alpha ** np.clip(lag, 0, None), 0.0)
        self.Ld = np.where(
            lag >= 1, np.clip(lag, 1, None) * alpha ** np.clip(lag - 1, 0, None), 0.0
        )
        q, _ = np.linalg.qr(nuisance)
        self.q = q
        self.theta = theta
        self.c = np.array([1 / (1 - alpha), theta / (1 - alpha) ** 2])
        self.n = n_weeks
        self._jax_value = jax.jit(self._value_jax)
        self._jax_grad = jax.jit(jax.grad(self._value_jax))

    def batch(self, u):
        """Criterion for each row of u (n_calendars x T), in NumPy."""
        u = np.atleast_2d(u)
        a = u @ self.L.T
        d = self.theta * (u @ self.Ld.T)
        a -= (a @ self.q) @ self.q.T
        d -= (d @ self.q) @ self.q.T
        i11, i12, i22 = (a * a).sum(1), (a * d).sum(1), (d * d).sum(1)
        det = i11 * i22 - i12**2
        c1, c2 = self.c
        with np.errstate(divide="ignore", invalid="ignore"):
            quad = (c1 * c1 * i22 - 2 * c1 * c2 * i12 + c2 * c2 * i11) / det
        return np.where(det > 1e-12 * i11 * i22, self.n * quad, np.inf)

    def _value_jax(self, u):
        w = jnp.stack([self.L @ u, self.theta * (self.Ld @ u)], axis=1)
        w = w - self.q @ (self.q.T @ w)
        c = jnp.asarray(self.c)
        return self.n * c @ jnp.linalg.solve(w.T @ w, c)

    def value(self, u):
        return float(self._jax_value(jnp.asarray(u)))

    def grad(self, u):
        return np.asarray(self._jax_grad(jnp.asarray(u)))


def project_sphere(u, variance):
    u = u - u.mean()
    return u * np.sqrt(len(u) * variance / np.sum(u**2))


def project_box(x, cap):
    """Euclidean projection onto {0 <= x <= cap, mean(x) = 1}."""
    lo, hi = -x.max(), cap - x.min()
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.clip(x + mid, 0.0, cap).mean() > 1.0:
            hi = mid
        else:
            lo = mid
    return np.clip(x + 0.5 * (lo + hi), 0.0, cap)


def descend(crit, x0, project, iterations):
    """Projected gradient with a step that grows on success and halves on failure."""
    x, f, step = x0, crit.value(x0), 0.5
    for _ in range(iterations):
        g = crit.grad(x)
        scale = np.abs(g).max()
        if not np.isfinite(scale) or scale == 0:
            break
        for _ in range(30):
            cand = project(x - step * g / scale)
            fc = crit.value(cand)
            if fc < f:
                x, f, step = cand, fc, step * 1.2
                break
            step *= 0.5
        else:
            break
    return x, f


def run_lengths(x, cap):
    """Calendar as alternating blocks, e.g. 'on 25, off 52, on 27'."""
    on = x > cap / 2
    edges = np.flatnonzero(np.diff(on.astype(int))) + 1
    blocks = np.split(on, edges)
    return ", ".join(f"{'on' if b[0] else 'off'} {len(b)}" for b in blocks)


def dominant_period(u):
    power = np.abs(np.fft.rfft(u - u.mean())) ** 2
    k = int(np.argmax(power[1:]) + 1)
    return len(u) / k, float(power[k] / power[1:].sum())


def sinusoid_scan(cfg, nuisances):
    n = cfg["n_weeks"]
    periods = np.arange(cfg["sinusoid_scan"]["periods_min"], n + 1, dtype=float)
    phases = np.linspace(0, np.pi, cfg["sinusoid_scan"]["n_phases"], endpoint=False)
    t = np.arange(n)
    rows = []
    for name, z in nuisances.items():
        for alpha in cfg["alphas"]:
            crit = Criterion(n, alpha, cfg["theta"], z)
            for period in periods:
                u = np.cos(2 * np.pi * t[None, :] / period + phases[:, None])
                u -= u.mean(1, keepdims=True)
                values = crit.batch(u) * np.mean(u**2, axis=1)
                k = int(np.argmin(values))
                rows.append(
                    {
                        "nuisance": name,
                        "alpha": alpha,
                        "period": period,
                        "phase": phases[k],
                        "scaled_var": values[k],
                        "asymptotic": float(
                            one_point_criterion(2 * np.pi / period, alpha)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def generic_sphere(cfg, nuisances, rng, scan):
    s = cfg["generic_sphere"]
    z = nuisances[s["nuisance"]]
    n = cfg["n_weeks"]
    rows, shapes = [], {}
    for alpha in cfg["alphas"]:
        crit = Criterion(n, alpha, cfg["theta"], z)
        best_f, best_u = np.inf, None
        for _ in range(s["restarts"]):
            u0 = project_sphere(rng.normal(size=n), 1.0)
            u, f = descend(crit, u0, lambda v: project_sphere(v, 1.0), s["iterations"])
            if f < best_f:
                best_f, best_u = f, u
        sub = scan[(scan.nuisance == s["nuisance"]) & (scan.alpha == alpha)]
        best_sin = sub.loc[sub.scaled_var.idxmin()]
        period, share = dominant_period(best_u)
        rows.append(
            {
                "alpha": alpha,
                "generic_scaled_var": best_f,
                "best_sinusoid_scaled_var": best_sin.scaled_var,
                "best_sinusoid_period": best_sin.period,
                "generic_dominant_period": period,
                "generic_dominant_share": share,
            }
        )
        shapes[alpha] = best_u
    return pd.DataFrame(rows), shapes


def onoff_and_box(cfg, nuisances, rng, sphere_shapes):
    """Best on/off calendar per (alpha, cap, minimum flight), then the generic
    optimum under the same cap and budget, started from the on/off optima, from
    the fixed-variance optimum pushed into the box, and from random points."""
    o, b = cfg["onoff"], cfg["generic_box"]
    z = nuisances[o["nuisance"]]
    n = cfg["n_weeks"]
    rows, shapes = [], {}
    for alpha in cfg["alphas"]:
        crit = Criterion(n, alpha, cfg["theta"], z)
        for cap in o["caps"]:
            duty = 1.0 / cap
            onoff_best = {}
            budget_weeks = int(round(n * duty))
            for min_flight in o["min_flight_weeks"]:
                best = (np.inf, None, None, None)
                for period in range(2, n + 1):
                    for on in range(max(1, min_flight), period - min_flight + 1):
                        xs = np.stack(
                            [
                                onoff_calendar(n, period, on, k, cap)
                                for k in range(period)
                            ]
                        )
                        # equal budget: exactly n * duty weeks at the cap
                        keep = np.isclose(xs.sum(1), budget_weeks * cap)
                        if not keep.any():
                            continue
                        values = crit.batch(xs[keep] - 1.0)
                        k = int(np.argmin(values))
                        if values[k] < best[0]:
                            best = (values[k], period, on, int(np.flatnonzero(keep)[k]))
                onoff_best[min_flight] = best

            def to_box(x, cap=cap):
                return project_box(x + 1.0, cap) - 1.0

            starts = [
                onoff_calendar(n, p, on, k, cap) - 1.0
                for _, p, on, k in onoff_best.values()
            ]
            starts.append(to_box(sphere_shapes[alpha] * (cap - 1.0)))
            starts += [
                to_box(rng.uniform(-1.0, cap - 1.0, n)) for _ in range(b["restarts"])
            ]
            box_f, box_u = np.inf, None
            for u0 in starts:
                u, f = descend(crit, to_box(u0), to_box, b["iterations"])
                if f < box_f:
                    box_f, box_u = f, u
            box_x = box_u + 1.0
            shapes[(alpha, cap)] = box_x
            for min_flight, (value, period, on, offset) in onoff_best.items():
                rows.append(
                    {
                        "alpha": alpha,
                        "cap": cap,
                        "duty": duty,
                        "min_flight_weeks": min_flight,
                        "best_period": period,
                        "best_on_weeks": on,
                        "best_offset": offset,
                        "best_blocks": run_lengths(
                            onoff_calendar(n, period, on, offset, cap), cap
                        ),
                        "generic_box_blocks": run_lengths(box_x, cap),
                        "onoff_var": value,
                        "generic_box_var": box_f,
                        "onoff_efficiency": box_f / value,
                        "box_share_at_bounds": float(
                            np.mean((box_x < 1e-3) | (box_x > cap - 1e-3))
                        ),
                        "box_switches": int(np.sum(np.abs(np.diff(box_x)) > cap / 2)),
                    }
                )
    return pd.DataFrame(rows), shapes


# Categorical slots 1-4 of the project palette, in fixed order, plus line styles
# so that series stay distinguishable without colour (two slots are below 3:1
# contrast on white).
SERIES = [
    ("#2a78d6", "-"),
    ("#eb6834", "--"),
    ("#1baf7a", "-."),
    ("#eda100", ":"),
]
INK, MUTED = "#1f1f1e", "#8a8984"


def _style(ax):
    ax.grid(True, color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)


def plot(scan, sphere_shapes, box_shapes, cfg, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = list(cfg["nuisance"])
    fig, axes = plt.subplots(
        1, len(cfg["alphas"]), figsize=(11, 3.2), sharex=True, sharey=True
    )
    for ax, alpha in zip(axes, cfg["alphas"], strict=True):
        for period in (52, 26, 52 / 3, 13):
            ax.axvline(period, color="#e6e5e0", lw=0.8, zorder=0)
        for (color, ls), name in zip(SERIES, names, strict=False):
            sub = scan[(scan.alpha == alpha) & (scan.nuisance == name)]
            ax.plot(sub.period, sub.scaled_var, color=color, ls=ls, lw=1.5, label=name)
        sub = scan[(scan.alpha == alpha) & (scan.nuisance == names[0])]
        ax.plot(sub.period, sub.asymptotic, color=INK, lw=0.8, label="asymptotic")
        ax.set_yscale("log")
        ax.set_ylim(0.8, 1e3)
        ax.set_title(f"alpha = {alpha}", fontsize=9, color=INK)
        ax.set_xlabel("period of the sinusoid (weeks)", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_ylabel("T V Var(g) / sigma^2 (log scale)", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(fig_dir / "finite_period_scan.pdf")
    plt.close(fig)

    alpha = 0.5 if 0.5 in sphere_shapes else cfg["alphas"][0]
    cap = cfg["onoff"]["caps"][0]
    weeks = np.arange(cfg["n_weeks"])
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
    axes[0].plot(weeks, sphere_shapes[alpha], color=SERIES[0][0], lw=1.5)
    axes[0].axhline(0, color=MUTED, lw=0.6)
    axes[0].set_title(
        f"Fixed spend variance (alpha = {alpha}): deviation from mean spend",
        fontsize=9,
        color=INK,
    )
    axes[1].step(weeks, box_shapes[(alpha, cap)], where="mid", color=SERIES[0][0])
    axes[1].set_title(
        f"0 <= spend <= {cap:g} x mean, fixed budget: spend / mean",
        fontsize=9,
        color=INK,
    )
    axes[1].set_xlabel("week", fontsize=8, color=INK)
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "finite_calendar_shapes.pdf")
    plt.close(fig)


def write_table(scan, sphere, onoff, cfg, path):
    """LaTeX rows for the paper; included as-is from the Overleaf figures folder."""
    nuis = cfg["generic_sphere"]["nuisance"]
    cap = cfg["onoff"]["caps"][0]
    flight = cfg["onoff"]["min_flight_weeks"][0]
    lines = [
        "% Generated by scripts/finite_calendars.py; do not edit by hand.",
        r"\begin{tabular}{lrrrlrr}",
        r"\toprule",
        r"$\alpha$ & \multicolumn{2}{c}{best sinusoid} & generic"
        r" & \multicolumn{3}{c}{on/off, cap " + f"{cap:g}" + r"} \\",
        r" & period & $TV\Var/\sigma^2$ & $TV\Var/\sigma^2$"
        r" & blocks (weeks) & $T\Var/\sigma^2$ & efficiency \\",
        r"\midrule",
    ]
    for alpha in cfg["alphas"]:
        sub = scan[(scan.nuisance == nuis) & (scan.alpha == alpha)]
        best = sub.loc[sub.scaled_var.idxmin()]
        gen = sphere[sphere.alpha == alpha].iloc[0]
        oo = onoff[
            (onoff.alpha == alpha)
            & (onoff.cap == cap)
            & (onoff.min_flight_weeks == flight)
        ].iloc[0]
        lines.append(
            f"{alpha:g} & {best.period:.0f} & {best.scaled_var:.3f}"
            f" & {gen.generic_scaled_var:.3f}"
            f" & {oo.best_blocks}"
            f" & {oo.onoff_var:.3f} & {oo.onoff_efficiency:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["n_weeks"]
    nuisances = {
        name: nuisance_matrix(n, spec["trend"], spec["n_fourier"])
        for name, spec in cfg["nuisance"].items()
    }
    with Timer() as timer:
        scan = sinusoid_scan(cfg, nuisances)
        sphere, sphere_shapes = generic_sphere(cfg, nuisances, rng, scan)
        onoff, box_shapes = onoff_and_box(cfg, nuisances, rng, sphere_shapes)

    out_dir.mkdir(parents=True, exist_ok=True)
    scan.to_csv(out_dir / "sinusoid_scan.csv", index=False)
    sphere.to_csv(out_dir / "generic_sphere.csv", index=False)
    onoff.to_csv(out_dir / "onoff.csv", index=False)
    pd.DataFrame(sphere_shapes).to_csv(out_dir / "generic_sphere_shapes.csv")
    pd.DataFrame({f"{a}_{c:g}": x for (a, c), x in box_shapes.items()}).to_csv(
        out_dir / "generic_box_shapes.csv"
    )
    plot(scan, sphere_shapes, box_shapes, cfg, fig_dir)
    write_table(scan, sphere, onoff, cfg, fig_dir / "finite_calendars_table.tex")
    write_meta(
        out_dir / "finite_calendars.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    best = scan.loc[scan.groupby(["nuisance", "alpha"]).scaled_var.idxmin()]
    print(best[["nuisance", "alpha", "period", "scaled_var", "asymptotic"]])
    print(sphere.round(4))
    print(onoff.round(4))
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/finite_calendars.yaml"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/finite_calendars")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
