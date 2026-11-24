import json

from mmm_design.meta import Timer, package_versions, write_meta


def test_write_meta_round_trip(tmp_path):
    with Timer() as timer:
        sum(range(1000))
    path = tmp_path / "toy.meta.json"
    write_meta(path, config={"draws": 10}, seed=1, duration_seconds=timer.seconds)
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert meta["config"] == {"draws": 10}
    assert meta["seed"] == 1
    assert meta["duration_seconds"] >= 0
    assert meta["cpu_count"] >= 1
    assert "numpy" in meta["packages"]


def test_missing_packages_are_skipped():
    versions = package_versions(("numpy", "surely-not-an-installed-package"))
    assert set(versions) == {"numpy"}
