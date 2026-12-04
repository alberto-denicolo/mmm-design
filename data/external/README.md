# Example datasets of open-source MMM libraries

Copied unchanged, for the identifiability index (`scripts/identifiability_index.py`)
and the geo case study (`scripts/geo_case_fit.py`, `scripts/geo_case_study.py`).

| folder | file | source | commit | licence |
| --- | --- | --- | --- | --- |
| `pymc_marketing` | `mmm_example.csv` | [pymc-labs/pymc-marketing](https://github.com/pymc-labs/pymc-marketing), `data/mmm_example.csv` | `947757989f9d60c7b241124433bd5855dcba6360` | Apache 2.0 |
| `robyn` | `dt_simulated_weekly.csv` | [facebookexperimental/Robyn](https://github.com/facebookexperimental/Robyn), `python/src/robyn/tutorials/resources/dt_simulated_weekly.csv` (the CSV export of the R package's `dt_simulated_weekly`) | `aab4226ed5e40196cdbd82ff7fbbff55e91e1f58` | MIT, Copyright (c) Meta Platforms, Inc. and its affiliates |
| `meridian` | `national_media.csv`, `geo_media.csv` | [google/meridian](https://github.com/google/meridian), `meridian/data/simulated_data/csv/national_media.csv` and `geo_media.csv` | `5de7618819453e792b66bd746ac700d7ab96e485` | Apache 2.0 |

The benchmark of Heusch (2026, arXiv 2608.21130) is not included: its
repository ([niklas-heusch/mmm-materials](https://github.com/niklas-heusch/mmm-materials))
has no licence and ships a notebook that generates the data rather than the
data themselves.
