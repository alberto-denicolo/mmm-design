"""Metadata written next to every experiment result.

Each script calls ``write_meta`` once at the end, so that every number in a
paper can be traced back to a configuration, a seed and a set of versions.
"""

import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import yaml

DEFAULT_PACKAGES = (
    "mmm-design",
    "numpy",
    "scipy",
    "jax",
    "numpyro",
    "pymc",
    "pymc-marketing",
    "arviz",
    "google-meridian",
    "tensorflow",
    "tensorflow-probability",
    "cmdstanpy",
)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def package_versions(packages=DEFAULT_PACKAGES):
    """Installed versions of ``packages``; missing ones are skipped."""
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def git_commit():
    # On GitHub Actions the checkout may be shallow but HEAD is always there.
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


class Timer:
    """Context manager that records wall-clock duration in seconds."""

    def __enter__(self):
        self._start = time.perf_counter()
        self.seconds = None
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        return False


def write_meta(path, *, config, seed, duration_seconds, extra=None):
    """Write ``<experiment>.meta.json`` and return the dictionary written."""
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config,
        "seed": seed,
        "duration_seconds": round(duration_seconds, 3),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "packages": package_versions(),
    }
    if extra:
        meta["extra"] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(meta, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return meta
