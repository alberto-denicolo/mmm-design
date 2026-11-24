"""Revenue cost of spend variation versus precision of the marginal ROAS.

One channel with geometric adstock and Hill saturation, intercept, trend and
Fourier seasonality, T weeks, budget fixed at the operating level. For each
calendar we compute, exactly:

- the average weekly change in channel revenue, counting the carryover that
  spills past the window (spend returns to its mean afterwards);
- the Cramer-Rao standard deviation of the long-run marginal ROAS
  g_m = beta S'(a_bar) / (1 - alpha), relative to g_m, in the model with
  (beta, K, s, alpha) all unknown and the nuisance profiled out.

Calendars: a slow sinusoid and an on/off calendar (the optima of the linear
theory) at increasing amplitude, a historical-looking AR(1) calendar, and
calendars optimised directly for log Var(g_m) + penalty * revenue loss with
gradients from JAX. The small-amplitude theory of the paper (linear
information, quadratic cost) is reported alongside.

    python scripts/price_of_information.py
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

from mmm_design.finite import (  # noqa: E402
    nuisance_matrix,
    roas_variance_finite,
    score_columns,
)
from mmm_design.meta import Timer, load_config, write_meta  # noqa: E402
from mmm_design.price import hill_derivatives  # noqa: E402

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]

SERIES = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"), ("#eda100", "D")]
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"


def hill_jax(a, half_sat, shape):
    return 1.0 / (1.0 + (half_sat / a) ** shape)


class Scenario:
    """Exact information and revenue for one operating point."""

    def __init__(self, cfg, a_bar_over_k):
        ch = cfg["channel"]
        self.n = cfg["n_weeks"]
        self.tail = cfg["tail_weeks"]
        self.alpha = ch["alpha"]
        self.half_sat = ch["half_saturation"]
        self.shape = ch["shape"]
        self.a_bar = a_bar_over_k * self.half_sat
        self.x_bar = self.a_bar * (1.0 - self.alpha)
        self.beta = ch["revenue_per_week"] / hill_jax(
            self.a_bar, self.half_sat, self.shape
        )
        self.revenue = ch["revenue_per_week"]
        self.sigma = cfg["noise_sd"]
        self.cap = cfg["spend_cap"] * self.x_bar
        z = nuisance_matrix(
            self.n, cfg["nuisance"]["trend"], cfg["nuisance"]["n_fourier"]
        )
        self.q = jnp.asarray(np.linalg.qr(z)[0])
        self.params = jnp.array([self.beta, self.half_sat, self.shape, self.alpha])
        self.c = jax.grad(self._marginal_roas)(self.params)
        self.g = float(self._marginal_roas(self.params))
        self.rel_var = jax.jit(self._rel_var)
        self.loss = jax.jit(self._loss)
        _, s1, s2 = hill_derivatives(self.a_bar, self.half_sat, self.shape)
        self.slope, self.curvature = float(s1), float(s2)

    def _adstock(self, x, alpha):
        def step(carry, x_t):
            carry = alpha * carry + x_t
            return carry, carry

        _, path = jax.lax.scan(step, self.x_bar / (1.0 - alpha), x)
        return path

    def _marginal_roas(self, p):
        beta, half_sat, shape, alpha = p
        a_bar = self.x_bar / (1.0 - alpha)
        slope = jax.grad(lambda a: hill_jax(a, half_sat, shape))(a_bar)
        return beta * slope / (1.0 - alpha)

    def _rel_var(self, x):
        def mean(p):
            return p[0] * hill_jax(self._adstock(x, p[3]), p[1], p[2])

        jac = jax.jacfwd(mean)(self.params)
        jac = jac - self.q @ (self.q.T @ jac)
        info = jac.T @ jac / self.sigma**2
        return self.c @ jnp.linalg.solve(info, self.c) / self.g**2

    def _loss(self, x):
        """Lost channel revenue per week of the window, as a fraction of revenue."""
        full = jnp.concatenate([x, jnp.full(self.tail, self.x_bar)])
        path = self._adstock(full, self.alpha)
        s_bar = hill_jax(self.a_bar, self.half_sat, self.shape)
        lost = self.beta * jnp.sum(s_bar - hill_jax(path, self.half_sat, self.shape))
        return lost / self.n / self.revenue

    def evaluate(self, x):
        x = jnp.asarray(x)
        return float(jnp.sqrt(self.rel_var(x))), float(self.loss(x))

    def small_amplitude(self, x, nuisance):
        """Linear-theory relative sd and quadratic-theory loss for the same calendar."""
        u = np.asarray(x) - self.x_bar
        theta_m = self.beta * self.slope
        var = self.sigma**2 * roas_variance_finite(u, self.alpha, theta_m, nuisance)
        g_lin = theta_m / (1.0 - self.alpha)
        # stationary adstock variance of the calendar, Var(A) = sum |H|^2 dxi
        a_dev = np.asarray(self._adstock(jnp.asarray(x), self.alpha)) - self.a_bar
        loss = -0.5 * self.beta * self.curvature * np.mean(a_dev**2) / self.revenue
        return float(np.sqrt(var) / g_lin), float(loss)

    def project(self, x):
        """Projection onto {0 <= x <= cap, mean(x) = x_bar}."""
        lo, hi = -x.max(), self.cap - x.min()
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if np.clip(x + mid, 0.0, self.cap).mean() > self.x_bar:
                hi = mid
            else:
                lo = mid
        return np.clip(x + 0.5 * (lo + hi), 0.0, self.cap)


def calendar_families(cfg, sc, rng):
    n = cfg["n_weeks"]
    t = np.arange(n)
    fam = cfg["families"]
    slow = np.cos(2 * np.pi * t / fam["slow_period_weeks"])
    slow = (slow - slow.mean()) / np.abs(slow - slow.mean()).max()
    quarter = n // 4
    onoff = np.where((t < quarter) | (t >= n - quarter), 1.0, -1.0)
    onoff -= onoff.mean()
    shapes = {"slow sinusoid": slow, "on/off": onoff}
    out = []
    for name, shape in shapes.items():
        for r in fam["amplitudes"]:
            out.append((name, r, sc.project(sc.x_bar * (1.0 + r * shape))))
    log_x = np.zeros(n)
    for i in range(1, n):
        log_x[i] = fam["historical_ar"] * log_x[i - 1] + rng.normal()
    for scale in fam["historical_scale"]:
        x = np.exp(scale * log_x)
        out.append(("historical AR(1)", scale, sc.project(sc.x_bar * x / x.mean())))
    return out


def optimise(cfg, sc, rng, penalty):
    o = cfg["optimised"]
    value_and_grad = jax.jit(
        jax.value_and_grad(lambda x: jnp.log(sc.rel_var(x)) + penalty * sc.loss(x))
    )
    best_f, best_x = np.inf, None
    for _ in range(o["restarts"]):
        x = sc.project(sc.x_bar * (1.0 + 0.5 * rng.normal(size=cfg["n_weeks"])))
        f, g = value_and_grad(jnp.asarray(x))
        f, step = float(f), 0.05 * sc.x_bar
        for _ in range(o["iterations"]):
            g = np.asarray(g)
            scale = np.abs(g).max()
            if not np.isfinite(scale) or scale == 0:
                break
            for _ in range(25):
                cand = sc.project(x - step * g / scale)
                fc, gc = value_and_grad(jnp.asarray(cand))
                if float(fc) < f:
                    x, f, g, step = cand, float(fc), gc, step * 1.2
                    break
                step *= 0.5
            else:
                break
        if f < best_f:
            best_f, best_x = f, x
    return best_x


def curvature_inflation(cfg, sc, x, nuisance):
    """Ratios of the sd of g_m: exact / linear and linear-with-curvature / linear.

    The second adds delta^2 and delta^3 as free regressors to the linear model,
    standing in for the unknown curvature of the response.
    """
    u = np.asarray(x) - sc.x_bar
    w = score_columns(u, sc.alpha, 1.0)
    d = w[:, 0]
    q = np.linalg.qr(nuisance)[0]
    c = np.array([1 / (1 - sc.alpha), 1 / (1 - sc.alpha) ** 2])
    sds = []
    for extra in ([], [d**2, d**3]):
        X = np.column_stack([w, *extra])
        resid = X - q @ (q.T @ X)
        cc = np.zeros(X.shape[1])
        cc[:2] = c
        sds.append(np.sqrt(cc @ np.linalg.solve(resid.T @ resid, cc)))
    rel_sd, _ = sc.evaluate(x)
    rel_lin, _ = sc.small_amplitude(x, nuisance)
    return rel_sd / rel_lin, sds[1] / sds[0]


def interpolate_loss(df, target):
    """Smallest loss at which a family reaches the target relative sd."""
    ok = df[df.rel_sd <= target]
    return float(ok.loss.min()) if len(ok) else np.nan


def plot(results, calendars, cfg, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    points = cfg["operating_points"]
    fig, axes = plt.subplots(1, len(points), figsize=(10, 3.8))
    for ax, point in zip(np.atleast_1d(axes), points, strict=True):
        sub = results[results.operating_point == point]
        for (color, marker), family in zip(SERIES, sub.family.unique(), strict=False):
            f = sub[sub.family == family].sort_values("loss")
            ax.plot(
                100 * f.loss,
                f.rel_sd,
                marker=marker,
                ms=4,
                lw=1.2,
                color=color,
                label=family,
            )
        theory = sub[sub.family == "slow sinusoid"].sort_values("loss_quadratic")
        ax.plot(
            100 * theory.loss_quadratic,
            theory.rel_sd_linear,
            color=INK,
            lw=0.8,
            ls="--",
            label="small-amplitude theory (slow sinusoid)",
        )
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_yscale("log")
        ax.set_xlabel(
            "revenue change from the calendar (% of channel revenue, + = loss)",
            fontsize=8,
            color=INK,
        )
        ax.set_title(f"operating point a_bar / K = {point:g}", fontsize=9, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK)
    np.atleast_1d(axes)[0].set_ylabel(
        "relative sd of marginal ROAS (log scale)", fontsize=8, color=INK
    )
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(fig_dir / "price_frontier.pdf")
    plt.close(fig)

    point = points[0]
    chosen = calendars[point]
    fig, axes = plt.subplots(
        len(chosen), 1, figsize=(7, 1.5 * len(chosen)), sharex=True
    )
    for ax, (label, x) in zip(np.atleast_1d(axes), chosen, strict=True):
        ax.step(np.arange(len(x)), x, where="mid", color=SERIES[0][0], lw=1.2)
        ax.set_title(label, fontsize=8, color=INK)
        ax.set_ylim(-0.05 * x.max(), 1.1 * cfg["spend_cap"] * x.mean())
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK)
    np.atleast_1d(axes)[-1].set_xlabel("week", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(fig_dir / "price_optimised_calendars.pdf")
    plt.close(fig)


def write_numbers(results, cfg, path, inflation):
    """LaTeX macros with the numbers quoted in the text; never typed by hand."""
    target = cfg["target_relative_sd"]
    sub = results[results.operating_point == cfg["operating_points"][0]]
    fam = {name: f for name, f in sub.groupby("family")}
    loss_opt = 100 * interpolate_loss(fam["optimised"], target)
    loss_slow = 100 * interpolate_loss(fam["slow sinusoid"], target)
    loss_hist = 100 * interpolate_loss(fam["historical AR(1)"], target)
    lines = [
        "% Generated by scripts/price_of_information.py; do not edit by hand.",
        rf"\newcommand{{\PriceTargetSD}}{{{100 * target:.0f}}}",
        rf"\newcommand{{\PriceLossOptimised}}{{{loss_opt:.1f}}}",
        rf"\newcommand{{\PriceLossSlow}}{{{loss_slow:.1f}}}",
        rf"\newcommand{{\PriceLossHistorical}}{{{loss_hist:.1f}}}",
        rf"\newcommand{{\PriceBestOnOffSD}}{{{fam['on/off'].rel_sd.min():.2f}}}",
        rf"\newcommand{{\PriceWeeks}}{{{cfg['n_weeks']}}}",
        rf"\newcommand{{\PriceInflationAmplitude}}{{{inflation[0]:g}}}",
        rf"\newcommand{{\PriceInflationExact}}{{{inflation[1]:.2f}}}",
        rf"\newcommand{{\PriceInflationCurvature}}{{{inflation[2]:.2f}}}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(config_path, out_dir, fig_dir):
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["seed"])
    nuisance = nuisance_matrix(
        cfg["n_weeks"], cfg["nuisance"]["trend"], cfg["nuisance"]["n_fourier"]
    )
    rows, kept, shown = [], [], {}
    inflation = None
    with Timer() as timer:
        for point in cfg["operating_points"]:
            sc = Scenario(cfg, point)
            cals = calendar_families(cfg, sc, rng)
            if inflation is None:
                amp = cfg["families"]["amplitudes"][0]
                x_small = next(
                    x for f, r, x in cals if f == "slow sinusoid" and r == amp
                )
                inflation = (amp, *curvature_inflation(cfg, sc, x_small, nuisance))
            for penalty in cfg["optimised"]["penalties"]:
                cals.append(("optimised", penalty, optimise(cfg, sc, rng, penalty)))
            shown[point] = []
            for family, setting, x in cals:
                rel_sd, loss = sc.evaluate(x)
                rel_lin, loss_quad = sc.small_amplitude(x, nuisance)
                rows.append(
                    {
                        "operating_point": point,
                        "family": family,
                        "setting": setting,
                        "rel_sd": rel_sd,
                        "loss": loss,
                        "rel_sd_linear": rel_lin,
                        "loss_quadratic": loss_quad,
                    }
                )
                kept.append(pd.Series(x / sc.x_bar, name=f"{point}|{family}|{setting}"))
            res = pd.DataFrame(rows)
            for family, setting in [
                ("slow sinusoid", 1.0),
                ("on/off", 1.0),
                ("optimised", cfg["optimised"]["penalties"][2]),
            ]:
                x = kept[
                    [s.name for s in kept].index(f"{point}|{family}|{setting}")
                ].to_numpy()
                r = res[
                    (res.operating_point == point)
                    & (res.family == family)
                    & (res.setting == setting)
                ].iloc[0]
                label = (
                    f"{family} ({'penalty' if family == 'optimised' else 'amplitude'}"
                    f" {setting:g}): relative sd {r.rel_sd:.2f},"
                    f" revenue change {-100 * r.loss:+.1f}%"
                )
                shown[point].append((label, x))

    results = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "price_of_information.csv", index=False)
    pd.concat(kept, axis=1).to_csv(out_dir / "calendars.csv", index_label="week")
    plot(results, shown, cfg, fig_dir)
    write_numbers(results, cfg, fig_dir / "price_numbers.tex", inflation)
    write_meta(
        out_dir / "price_of_information.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
    )
    pd.set_option("display.width", 200)
    print(results.round(4).to_string())
    print(f"run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/price_of_information.yaml"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/price_of_information"
    )
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    main(args.config, args.out, args.figures)
