"""Run the PyMC-Marketing README quickstart on its example data.

Checks that the PyMC environment installs and samples. Writes a short summary
CSV and a .meta.json to results/smoke/.

    python scripts/env_smoke/pymc_marketing_quickstart.py
"""

import argparse
from importlib import metadata
from pathlib import Path

import arviz as az
import pandas as pd
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

from mmm_design.meta import Timer, load_config, write_meta

ROOT = Path(__file__).resolve().parents[2]

# Pinned to the release tag matching the lock file, not to main, so the data
# cannot change under us. pymc_marketing.paths.data_dir is avoided on purpose:
# it resolves relative to the *current* project root, which here is ours.
DATA_URL = (
    "https://raw.githubusercontent.com/pymc-labs/pymc-marketing/"
    "{version}/data/mmm_example.csv"
)


def main(config_path, out_dir):
    config = load_config(config_path)
    seed = config["seed"]
    settings = config["pymc_marketing"]

    url = DATA_URL.format(version=metadata.version("pymc-marketing"))
    data = pd.read_csv(url, parse_dates=["date_week"])

    mmm = MMM(
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        date_column="date_week",
        channel_columns=["x1", "x2"],
        control_columns=["event_1", "event_2", "t"],
        yearly_seasonality=2,
    )
    X = data.drop("y", axis=1)
    y = data["y"]

    with Timer() as timer:
        idata = mmm.fit(
            X,
            y,
            chains=settings["chains"],
            draws=settings["draws"],
            tune=settings["tune"],
            target_accept=settings["target_accept"],
            random_seed=seed,
            progressbar=False,
        )

    summary = az.summary(idata, var_names=["adstock_alpha", "saturation_lam"])
    divergences = int(idata["sample_stats"]["diverging"].sum())

    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "pymc_marketing_quickstart.csv")
    write_meta(
        out_dir / "pymc_marketing_quickstart.meta.json",
        config=config,
        seed=seed,
        duration_seconds=timer.seconds,
        extra={"data_url": url, "n_weeks": len(data), "divergences": divergences},
    )
    print(summary)
    print(f"divergences: {divergences}, sampling time: {timer.seconds:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/env_smoke.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results/smoke")
    args = parser.parse_args()
    main(args.config, args.out)
