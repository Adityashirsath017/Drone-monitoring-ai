"""Dashboard API tests (AT-07/AT-08/AT-11) using the Flask test client.

The app is created with the real model (loads once per module) and
with MongoDB absent, so store-dependent routes must fail gracefully.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dashboard.app import create_app  # noqa: E402
from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="module")
def client():
    app = create_app(load_config())
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_dashboard_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"DRONE MONITORING AI" in r.data
    assert b"AI predictions" in r.data


def test_api_state_structure(client):
    r = client.get("/api/state")
    assert r.status_code == 200
    s = r.get_json()
    assert s["status"] in ("idle", "running", "stopped", "completed", "error")
    assert "model" in s and "metrics" in s
    assert s["model"]["status"] == "loaded"
    assert s["model"]["classes"] == ["drone", "bird", "clutter"]
    assert "ranked_tracks" in s and "mother_id" in s and "cues" in s


def test_api_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    h = r.get_json()
    assert h["cpu_percent"] >= 0
    assert h["memory"]["total_mb"] > 0
    assert h["device"] in ("cpu",) or h["device"].startswith("cuda")


def test_control_unknown_action_is_clear_error(client):
    r = client.post("/api/control", json={"action": "explode"})
    assert r.status_code == 400
    assert "unknown action" in r.get_json()["error"]


def test_control_start_missing_source_is_clear_error(client):
    r = client.post("/api/control", json={"action": "start", "source": "data/raw/nope.mp4"})
    assert r.status_code == 400
    assert "not found" in r.get_json()["error"]


def test_control_reset_returns_idle(client):
    r = client.post("/api/control", json={"action": "reset"})
    assert r.status_code == 200
    assert r.get_json()["status"] == "idle"


def test_cue_endpoints_answer(client):
    r = client.get("/cue/latest")
    assert r.status_code == 200
    assert isinstance(r.get_json(), list)
    r = client.get("/cue/history")
    assert r.status_code == 200
    assert isinstance(r.get_json(), list)


def test_sessions_without_mongo_is_graceful(client):
    # MongoDB may or may not be running in the test env; either the
    # route returns sessions, or a clear 503 explaining MongoDB.
    r = client.get("/api/sessions")
    assert r.status_code in (200, 503)
    if r.status_code == 503:
        assert "MongoDB" in r.get_json()["error"]
