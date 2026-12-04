import numpy as np
import pytest
from fastapi.testclient import TestClient

from service.api import app

client = TestClient(app)


def spend(n=52, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "tv": (10 + 2 * rng.normal(size=n)).clip(0).tolist(),
        "search": np.where(np.arange(n) % 12 < 4, 20.0, 2.0).tolist(),
    }


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_index_returns_one_entry_per_channel():
    r = client.post("/index", json={"spend": spend(), "quality": "fast"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [c["channel"] for c in body["channels"]] == ["tv", "search"]
    for c in body["channels"]:
        assert c["index"] > 0.5
        assert len(c["best_calendar"]) == 52
        assert np.isclose(np.mean(c["best_calendar"]), 1.0)
    tv, search = body["channels"]
    assert tv["index"] > search["index"]


def test_flighting_respects_budget_and_cap():
    r = client.post("/flighting", json={"n_weeks": 30, "spend_cap": 1.5})
    assert r.status_code == 200, r.text
    cal = np.array(r.json()["calendar"])
    assert len(cal) == 30
    assert np.isclose(cal.mean(), 1.0)
    assert cal.min() >= 0 and cal.max() <= 1.5 + 1e-9


def test_information():
    r = client.post(
        "/information",
        json={"spend": spend(), "alpha": [0.5, 0.3], "contribution": 20, "noise_sd": 5},
    )
    assert r.status_code == 200, r.text
    sds = r.json()["roas_relative_sd"]
    assert len(sds) == 2 and all(s > 0 for s in sds)


@pytest.mark.parametrize(
    "payload",
    [
        {"spend": {"tv": [1.0] * 10}},  # too short
        {"spend": {"tv": [1.0] * 30, "radio": [1.0] * 31}},  # unequal lengths
        {"spend": {"tv": [-1.0] + [1.0] * 29}},  # negative spend
        {"spend": {"tv": [0.0] * 30}},  # never spent
        {"spend": {"tv": [1.0] * 30}, "prior": {"alpha": [1.5, 0.1]}},  # bad prior
        {"spend": {"tv": [1.0] * 30}, "quality": "best"},  # unknown quality
    ],
)
def test_bad_requests_are_rejected(payload):
    assert client.post("/index", json=payload).status_code == 422


def test_interface_runs():
    from streamlit.testing.v1 import AppTest

    app_test = AppTest.from_file("../ui.py", default_timeout=60).run()
    assert not app_test.exception
    assert app_test.title[0].value == "mmm-design"
