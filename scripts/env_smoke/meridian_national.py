"""Fit Meridian on its simulated national dataset with a short chain.

Checks that the Meridian environment installs and samples on CPU. Writes the
posterior ROI summary and a .meta.json to results/smoke/.

    python scripts/env_smoke/meridian_national.py
"""

import argparse
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from meridian import constants
from meridian.data import data_frame_input_data_builder
from meridian.model import model, prior_distribution, spec

from mmm_design.meta import Timer, load_config, write_meta

ROOT = Path(__file__).resolve().parents[2]

DATA_URL = (
    "https://raw.githubusercontent.com/google/meridian/v{version}/"
    "meridian/data/simulated_data/csv/national_all_channels.csv"
)
CHANNELS = [f"Channel{i}" for i in range(5)]


def build_input_data(df):
    builder = data_frame_input_data_builder.DataFrameInputDataBuilder(
        kpi_type="non_revenue",
        default_kpi_column="conversions",
        default_revenue_per_kpi_column="revenue_per_conversion",
    )
    builder = (
        builder.with_kpi(df)
        .with_revenue_per_kpi(df)
        .with_controls(
            df, control_cols=["sentiment_score_control", "competitor_sales_control"]
        )
        .with_media(
            df,
            media_cols=[f"{c}_impression" for c in CHANNELS],
            media_spend_cols=[f"{c}_spend" for c in CHANNELS],
            media_channels=CHANNELS,
        )
    )
    return builder.build()


def main(config_path, out_dir):
    # Imported here so that the module docstring and --help work even when the
    # JAX substrate of TFP fails to import.
    import tensorflow_probability.substrates.jax as tfp_jax

    config = load_config(config_path)
    seed = config["seed"]
    settings = config["meridian"]

    url = DATA_URL.format(version=metadata.version("google-meridian"))
    df = pd.read_csv(url)
    data = build_input_data(df)

    prior = prior_distribution.PriorDistribution(
        roi_m=tfp_jax.distributions.LogNormal(
            np.float64(0.2), np.float64(0.9), name=constants.ROI_M
        )
    )
    mmm = model.Meridian(input_data=data, model_spec=spec.ModelSpec(prior=prior))

    with Timer() as timer:
        mmm.sample_posterior(
            n_chains=settings["n_chains"],
            n_adapt=settings["n_adapt"],
            n_burnin=settings["n_burnin"],
            n_keep=settings["n_keep"],
            seed=seed,
        )

    roi = mmm.inference_data.posterior["roi_m"]
    summary = pd.DataFrame(
        {
            "mean": roi.mean(("chain", "draw")).values,
            "sd": roi.std(("chain", "draw")).values,
        },
        index=pd.Index(CHANNELS, name="channel"),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "meridian_national.csv")
    write_meta(
        out_dir / "meridian_national.meta.json",
        config=config,
        seed=seed,
        duration_seconds=timer.seconds,
        extra={"data_url": url, "n_weeks": len(df)},
    )
    print(summary)
    print(f"sampling time: {timer.seconds:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/env_smoke.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results/smoke")
    args = parser.parse_args()
    main(args.config, args.out)
