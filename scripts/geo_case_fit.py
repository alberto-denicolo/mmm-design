"""Fit Meridian's geo model to its geo sample data and save what the design needs.

Default priors (log-normal geo media effects, eta_m ~ HalfNormal(1)); the
posterior of eta_m is the spread tau of the log region effects, and the
national marginal ROI and its spread give the current uncertainty about the
effect of a typical region. Runs in the meridian environment.

    python scripts/geo_case_fit.py
"""

import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from meridian.analysis import analyzer
from meridian.data import data_frame_input_data_builder
from meridian.model import model, spec

from mmm_design.meta import Timer, load_config, write_meta

ROOT = Path(__file__).resolve().parents[1]


def build(cfg):
    d = cfg["data"]
    frame = pd.read_csv(ROOT / d["file"])
    channels = d["channels"]
    builder = data_frame_input_data_builder.DataFrameInputDataBuilder(
        kpi_type="non_revenue", default_kpi_column=d["kpi"]
    )
    input_data = (
        builder.with_kpi(frame)
        .with_revenue_per_kpi(frame, revenue_per_kpi_col=d["revenue_per_kpi"])
        .with_population(frame)
        .with_controls(frame, control_cols=d["controls"])
        .with_media(
            frame,
            media_cols=[f"{c}_impression" for c in channels],
            media_spend_cols=[f"{c}_spend" for c in channels],
            media_channels=channels,
        )
        .build()
    )
    return model.Meridian(input_data=input_data, model_spec=spec.ModelSpec())


def quantiles(x, prefix):
    q = np.quantile(x, [0.1, 0.5, 0.9])
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_sd": float(np.std(x)),
        f"{prefix}_q10": float(q[0]),
        f"{prefix}_q50": float(q[1]),
        f"{prefix}_q90": float(q[2]),
    }


def main(config_path, out_dir):
    cfg = load_config(config_path)
    s = cfg["meridian"]["sampler"]
    logging.getLogger("absl").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    with Timer() as timer:
        mmm = build(cfg)
        mmm.sample_posterior(
            n_chains=s["n_chains"],
            n_adapt=s["n_adapt"],
            n_burnin=s["n_burnin"],
            n_keep=s["n_keep"],
            seed=cfg["seed"],
        )
        post = mmm.inference_data.posterior
        mroi = np.asarray(
            analyzer.Analyzer(mmm).marginal_roi()
        )  # (chain, draw, channel)
        rows = []
        for i, ch in enumerate(cfg["data"]["channels"]):
            row = {"channel": ch}
            row.update(quantiles(post["eta_m"].values[..., i].ravel(), "eta"))
            row.update(quantiles(post["roi_m"].values[..., i].ravel(), "roi"))
            row.update(quantiles(mroi[..., i].ravel(), "mroi"))
            row.update(quantiles(np.log(mroi[..., i].ravel()), "log_mroi"))
            row.update(quantiles(post["alpha_m"].values[..., i].ravel(), "alpha"))
            row.update(quantiles(post["ec_m"].values[..., i].ravel(), "ec"))
            rows.append(row)
        divergent = int(np.sum(mmm.inference_data.sample_stats["diverging"].values))
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "meridian_fit.csv", index=False)
    write_meta(
        out_dir / "meridian_fit.meta.json",
        config=cfg,
        seed=cfg["seed"],
        duration_seconds=timer.seconds,
        extra={"divergent_transitions": divergent},
    )
    cols = [
        "channel",
        "eta_q50",
        "eta_q10",
        "eta_q90",
        "mroi_q50",
        "log_mroi_sd",
        "alpha_q50",
    ]
    print(table[cols].round(3).to_string(index=False))
    print(f"divergent transitions: {divergent}; run time: {timer.seconds:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/geo_case.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results/geo_case")
    args = parser.parse_args()
    main(args.config, args.out)
