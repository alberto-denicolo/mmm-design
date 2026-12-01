# Environments

The project uses four Python environments. They are kept apart because the
inference stacks pin incompatible versions of shared dependencies (for example,
Meridian 2.2.1 resolves to ArviZ 0.x and NumPy 2.3, while PyMC-Marketing 1.5.0
needs ArviZ >= 1.2).

| Environment | Lock file | Python | Used for |
| --- | --- | --- | --- |
| core | `requirements-lock.txt` | 3.11, 3.12 | the `mmm_design` package, tests, CI |
| pymc | `envs/pymc/requirements-lock.txt` | 3.12 | PyMC-Marketing, hand-written PyMC models |
| numpyro | `envs/numpyro/requirements-lock.txt` | 3.12 | NumPyro models, NUTS checks of the Laplace approximation |
| meridian | `envs/meridian/requirements-lock.txt` | 3.12 | Google Meridian |

The core lock includes JAX through the `jax` extra. JAX 0.12 dropped Python
3.11, so the lock resolves JAX 0.10.2 on 3.11 and 0.12.1 on 3.12.

## Lock files

Each `requirements.in` lists what we ask for; the lock file next to it lists the
exact versions that were resolved. Locks are generated with
[uv](https://docs.astral.sh/uv/) in universal mode, so the same file works on
Windows, Linux and macOS (platform-specific lines carry markers such as
`; sys_platform == 'win32'`):

```
uv pip compile envs/pymc/requirements.in --universal --python-version 3.12 -o envs/pymc/requirements-lock.txt
uv pip compile pyproject.toml --extra dev --extra jax --universal --python-version 3.11 -o requirements-lock.txt
```

To change a version, edit the `.in` file (or `pyproject.toml`) and regenerate
the lock; never edit a lock by hand.

## Creating an environment on Windows (PowerShell)

Install uv once:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then, from the folder of the repository:

```
uv venv .venv-pymc --python 3.12
uv pip install --python .venv-pymc -r envs/pymc/requirements-lock.txt
uv pip install --python .venv-pymc --no-deps -e .
.venv-pymc\Scripts\python scripts\env_smoke\pymc_marketing_quickstart.py
```

uv downloads Python 3.12 by itself if it is missing. Replace `pymc` with
`numpyro` or `meridian` for the other two stacks; the smoke scripts are
`numpyro_adstock.py` and `meridian_national.py`.

On Windows, PyTensor (used by PyMC) compiles C code at run time. Without a C
compiler it falls back to a much slower Python mode and prints a warning; for
the smoke test this does not matter.

## Smoke tests

`scripts/env_smoke/` has one script per stack. Each fits a small model with
short chains and writes a CSV summary and a `.meta.json` to `results/smoke/`.
The GitHub workflow `envs.yml` runs all three on Linux when an environment
changes, every Monday, or by hand (Actions → Environments → Run workflow); the
outputs are attached to the run as artifacts.

## Running a script on GitHub Actions

Actions -> Run experiment -> Run workflow asks for the script, an optional
config, the commit message for the outputs and the environment (`core`,
`numpyro`, `pymc` or `meridian`). The workflow installs that environment's
lock file plus the package, runs the script and commits `results/` and
`figures/`. Scripts that use NumPyro (for example `laplace_check.py`) must be
run with `numpyro`; the numpyro environment includes pandas and matplotlib for
this reason.

## Long runs split into shards

Actions -> Run sharded experiment runs a fit script as ten parallel jobs
(`--shard 0..9 --n-shards 10`), each writing one file to the shards folder,
then collects the files, runs the summary script in the core environment and
commits `results/` and `figures/`. Every task carries its own seed, so the
numbers do not depend on the number of shards.

Both workflows commit through `.github/scripts/commit-results.sh`: if another
run has pushed in the meantime, the results commit is replayed on top and the
push retried, so several runs can be started together as long as they write
different files. (A concurrency group would serialise them, but GitHub
cancels every pending run but the latest in a group, which loses results.)
