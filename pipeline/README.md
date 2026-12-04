# Data pipeline

dbt project on DuckDB that turns the example datasets in `data/external/`
into tested tables:

| Layer | Models | What they do |
| --- | --- | --- |
| staging | `stg_pymc_marketing`, `stg_robyn`, `stg_meridian_national`, `stg_meridian_geo` | read one CSV each; common names: `week`, `geo`, `revenue`, `spend_<channel>`, `control_<name>` |
| intermediate | `int_spend`, `int_controls`, `int_sales` | stack the datasets in long format |
| marts | `mart_dataset_summary`, `mart_channel_summary`, `mart_geo_spend`, `mart_identifiability_index` | one row per dataset; spend descriptors per channel; regions of the geo dataset; the index computed with mmm-design |

The seed `datasets.csv` records source, commit and licence of every dataset.
Tests check keys, missing values, negative spend or revenue, gaps between
weeks and that spend and revenue cover the same weeks. Marts are also
written to `results/pipeline/` as Parquet and CSV.

## Running

On GitHub: Actions -> Data pipeline -> Run workflow (it also runs on every
push that changes the pipeline, the data or the dbt environment).

Locally, from the repository root:

```
uv venv .venv-dbt --python 3.12
uv pip install --python .venv-dbt -r envs/dbt/requirements-lock.txt
uv pip install --python .venv-dbt --no-deps -e .
mkdir -p results/pipeline
.venv-dbt/bin/dbt build --project-dir pipeline --profiles-dir pipeline
```

The warehouse is `pipeline/target/mmm.duckdb`; it is rebuilt from scratch by
every build and is not committed.

## Adding a dataset

1. Copy the CSV to `data/external/<name>/` and add a row to `seeds/datasets.csv`.
2. Add it to `models/sources.yml` and write `models/staging/stg_<name>.sql`
   with the common column names.
3. Add the staging model to the lists in `int_spend.sql`, `int_controls.sql`
   and `int_sales.sql`, and its name to the accepted values in
   `intermediate.yml`.
