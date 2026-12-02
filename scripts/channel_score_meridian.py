"""Meridian's channel calibration score on the datasets of the identifiability index.

Each dataset is fitted with Meridian's national model and default priors (ROI
parametrisation), spend used as media, and the same nuisance as the index
(trend, two Fourier pairs and the dataset's controls) passed as controls.
Meridian's model reviewer then gives, per channel, its calibration score and
the three components behind it: the spend-weighted ROI, the posterior
relative width of the ROI over the prior's, and the largest correlation of the
channel with a control. Runs in the meridian environment.

    python scripts/channel_score_meridian.py
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from meridian.analysis.review import results as review_results
from meridian.analysis.review import reviewer
from meridian.data import data_frame_input_data_builder
from meridian.model import model, spec

from mmm_design.identifiability import nuisance_basis
from mmm_design.meta import Timer, load_config, write_meta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from identifiability_index import load_dataset  # noqa: E402


def build(spec_cfg, nuis):
    data = pd.read_csv(ROOT / spec_cfg["file"])
    spend, controls = load_dataset(spec_cfg)
    raw = data[list(spec_cfg["channels"])].to_numpy(dtype=float).T
    n_ch, n = spend.shape
    q = nuisance_basis(n, controls, nuis["trend"], nuis["n_fourier"])
    names = [f"control_{j}" for j in range(q.shape[1] - 1)]
    frame = pd.DataFrame(q[:, 1:] * np.sqrt(n), columns=names)  # drop the intercept
    frame["time"] = pd.date_range("2020-01-05", periods=n, freq="W-SUN").strftime(
        "%Y-%m-%d"
    )
    frame["kpi"] = data[spec_cfg["kpi"]].to_numpy(dtype=float)
    if "revenue_per_kpi" in spec_cfg:
        frame["kpi"] *= data[spec_cfg["revenue_per_kpi"]].to_numpy(dtype=float)
    channels = list(spec_cfg["channels"].values())
    media_cols, spend_cols = [], []
    for c in range(n_ch):
        frame[f"spend_{c}"] = raw[c]
        frame[f"media_{c}"] = raw[c]
        spend_cols.append(f"spend_{c}")
        media_cols.append(f"media_{c}")
    builder = data_frame_input_data_builder.DataFrameInputDataBuilder(
        kpi_type="revenue", default_kpi_column="kpi"
    )
    input_data = (
        builder.with_kpi(frame)
        .with_controls(frame, control_cols=names)
        .with_media(
            frame,
            media_cols=media_cols,
            media_spend_cols=spend_cols,
            media_channels=channels,
        )
        .build()
    )
    return model.Meridian(input_data=input_data, model_spec=spec.ModelSpec())


def channel_rows(summary, label):
    by_channel = {}
    for r in summary.results:
        if isinstance(r, review_results.ImplausibleROICheckResult):
            for cr in r.channel_results:
                by_channel.setdefault(cr.channel_name, {}).update(
                    roi_mean=float(cr.roi_mean), spend_share=float(cr.spend_share)
                )
        elif isinstance(r, review_results.HighVarianceCheckResult):
            for cr in r.channel_results:
                by_channel.setdefault(cr.channel_name, {}).update(
                    relative_width_ratio=float(cr.relative_width_ratio)
                )
        elif isinstance(r, review_results.PotentialBiasCheckResult):
            for cr in r.channel_results:
                by_channel.setdefault(cr.channel_name, {}).update(
                    max_abs_correlation_controls=float(cr.max_abs_correlation)
                )
    scores = summary.channel_calibration_scores
    return [
        {
            "dataset": label,
            "channel": ch,
            "calibration_score": float(scores.get(ch, np.nan)),
            **values,
        }
        for ch, values in by_channel.items()
    ]


def main(config_path, out_dir):
    cfg = load_config(config_path)
    s = cfg["meridian"]["sampler"]
    logging.getLogger("absl").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    rows = []
    with Timer() as timer:
        for i, spec_cfg in enumerate(cfg["datasets"].values()):
            mmm = build(spec_cfg, cfg["nuisance"])
            mmm.sample_posterior(
                n_chains=s["n_chains"],
                n_adapt=s["n_adapt"],
                n_burnin=s["n_burnin"],
                n_keep=s["n_keep"],
                seed=cfg["seed"] + i,
            )
            summary = reviewer.ModelReviewer(mmm).run()
            print(
                spec_cfg["label"],
                summary.overall_status,
                round(summary.health_score, 1),
            )
            rows += channel_rows(summary, spec_cfg["label"])
    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "channel_score_meridian.csv", index=False)
    write_meta(
        out_dir / "channel_score_meridian.meta.json",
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
    args = parser.parse_args()
    main(args.config, args.out)
