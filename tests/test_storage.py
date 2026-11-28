"""Tests for MongoStore against the real local mongod.

Uses the isolated ``drone_monitoring_test`` database, dropped before
and after every test. No mocks, no mongomock.
"""

from datetime import datetime, timezone

import pytest

from src.storage.mongo_store import MongoStore

URI = "mongodb://127.0.0.1:27017"
DB = "drone_monitoring_test"


@pytest.fixture()
def store():
    s = MongoStore(uri=URI, db_name=DB)
    s.client.drop_database(DB)
    # Re-create indexes after the drop.
    s._ensure_indexes()
    yield s
    s.client.drop_database(DB)
    s.close()


def _session_meta(session_id="sess-001"):
    return {
        "session_id": session_id,
        "source": "demo_eo.mp4",
        "source_type": "file",
        "model_name": "yolo11s",
        "model_path": "models/yolo11s.pt",
        "config": {"conf": 0.25, "iou": 0.45, "tracker": "bytetrack",
                   "imgsz": 640, "classes": [0, 1, 2]},
        "started_at": datetime(2026, 11, 28, 6, 0, tzinfo=timezone.utc),
    }


def _detection(track_id=1, cls="drone", conf=0.9):
    return {
        "track_id": track_id,
        "class": cls,
        "class_id": 0 if cls == "drone" else 1,
        "conf": conf,
        "x1": 10, "y1": 20, "x2": 110, "y2": 120,
        "xc": 0.09, "yc": 0.11, "w": 0.16, "h": 0.16,
        # Extra pipeline keys (threat/rank/mother) must pass through.
        "threat": 0.8, "rank": 1, "is_drone": True,
        "time_to_reach_s": 12.5, "mother": False,
    }


def test_ping(store):
    assert store.ping() is True


def test_create_and_get_session(store):
    sid = store.create_session(_session_meta())
    assert sid == "sess-001"
    doc = store.get_session(sid)
    assert doc is not None
    assert doc["source"] == "demo_eo.mp4"
    assert doc["source_type"] == "file"
    assert doc["status"] == "running"
    assert doc["config"]["conf"] == 0.25
    assert doc["config"]["tracker"] == "bytetrack"
    assert isinstance(doc["started_at"], datetime)
    assert isinstance(doc["_id"], str)  # ObjectId converted to str


def test_create_session_auto_id(store):
    sid = store.create_session({"source": "cam0", "source_type": "camera"})
    assert sid and len(sid) == 32  # uuid4 hex
    assert store.get_session(sid) is not None


def test_get_session_missing_returns_none(store):
    assert store.get_session("nope") is None


def test_frame_results_round_trip(store):
    sid = store.create_session(_session_meta())
    store.add_frame_results(sid, 0, 0.0, 12.5, [_detection()])
    store.add_frame_results(sid, 1, 33.0, 11.0,
                            [_detection(track_id=1, conf=0.92),
                             _detection(track_id=2, cls="bird", conf=0.7)])
    frames = store.get_frame_results(sid)
    assert len(frames) == 2
    assert [f["frame_no"] for f in frames] == [0, 1]
    assert frames[0]["latency_ms"] == 12.5
    assert frames[1]["detections"][1]["class"] == "bird"
    # Extra keys survive the round-trip untouched.
    assert frames[0]["detections"][0]["threat"] == 0.8
    assert frames[0]["detections"][0]["mother"] is False
    # frames_processed counter incremented.
    assert store.get_session(sid)["frames_processed"] == 2
    # limit works.
    assert len(store.get_frame_results(sid, limit=1)) == 1


def test_track_upsert_accumulation(store):
    sid = store.create_session(_session_meta())
    store.upsert_track(sid, 1, 0, "drone", 0, 0.8)
    store.upsert_track(sid, 1, 0, "drone", 5, 0.9)
    store.upsert_track(sid, 1, 0, "drone", 10, 0.85)
    store.upsert_track(sid, 2, 1, "bird", 3, 0.6)
    tracks = store.get_tracks(sid)
    assert len(tracks) == 2
    t1 = tracks[0]
    assert t1["track_id"] == 1
    assert t1["first_frame"] == 0
    assert t1["last_frame"] == 10
    assert t1["frames_seen"] == 3
    assert t1["max_conf"] == 0.9
    assert abs(t1["mean_conf"] - (0.8 + 0.9 + 0.85) / 3) < 1e-9
    assert t1["class"] == "drone"
    assert "_conf_sum" not in t1  # internal accumulator hidden
    assert tracks[1]["frames_seen"] == 1


def test_finish_session(store):
    sid = store.create_session(_session_meta())
    summary = {
        "fps_mean": 29.5,
        "latency_ms_mean": 11.2,
        "latency_ms_p95": 18.0,
        "max_simultaneous_tracks": 4,
        "detections_total": 120,
        "per_class_counts": {"drone": 100, "bird": 20},
        "mother_id": 3,
        "mother_conf": 0.91,
    }
    store.finish_session(sid, summary)
    doc = store.get_session(sid)
    assert doc["status"] == "completed"
    assert doc["summary"]["fps_mean"] == 29.5
    assert doc["summary"]["mother_id"] == 3  # extra keys stored as-is
    assert isinstance(doc["ended_at"], datetime)


def test_finish_session_missing_raises(store):
    with pytest.raises(ValueError):
        store.finish_session("nope", {})


def test_add_event(store):
    sid = store.create_session(_session_meta())
    store.add_event(sid, "info", "pipeline started")
    store.add_event(sid, "warning", "low fps")
    docs = list(store.events.find({"session_id": sid}).sort("at", 1))
    assert len(docs) == 2
    assert docs[0]["type"] == "info"
    assert docs[1]["message"] == "low fps"
    assert isinstance(docs[0]["at"], datetime)


def test_save_and_get_evaluation(store):
    report = {
        "eval_id": "eval-001",
        "video": "demo_eo.mp4",
        "gt_path": "data/annotations/demo_eo_gt.json",
        "model_path": "models/yolo11s.pt",
        "conf": 0.25,
        "iou_threshold": 0.45,
        "frames_evaluated": 300,
        "duration_s": 10.0,
        "per_class": {
            "drone": {"precision": 0.9, "recall": 0.8, "f1": 0.85,
                      "tp": 80, "fp": 9, "fn": 20},
            "bird": {"precision": 0.7, "recall": 0.6, "f1": 0.65,
                     "tp": 30, "fp": 13, "fn": 20},
            "clutter": {"precision": 0.5, "recall": 0.4, "f1": 0.44,
                        "tp": 4, "fp": 4, "fn": 6},
        },
        "false_alarm_rate_per_min": 1.2,
        "bird_called_drone": 3,
        "clutter_called_drone": 1,
        "latency": {"infer_ms_mean": 11.0, "infer_ms_p95": 18.0,
                    "fps_mean": 30.0, "wall_clock_fps": 29.0},
        "tracking": {"max_simultaneous_drone_tracks": 5,
                     "id_switches": 2,
                     "mean_pred_track_lifetime_frames": 42.0},
    }
    eid = store.save_evaluation(report)
    assert eid == "eval-001"
    got = store.get_evaluation(eid)
    assert got is not None
    assert got["frames_evaluated"] == 300
    assert got["per_class"]["drone"]["f1"] == 0.85
    assert got["tracking"]["id_switches"] == 2
    assert isinstance(got["created_at"], datetime)
    assert store.get_evaluation("missing") is None


def test_list_sessions_ordering(store):
    store.create_session(_session_meta("s-old"))
    store.create_session(
        {**_session_meta("s-new"),
         "started_at": datetime(2026, 11, 28, 7, 0, tzinfo=timezone.utc)}
    )
    sessions = store.list_sessions()
    assert [s["session_id"] for s in sessions] == ["s-new", "s-old"]
    assert len(store.list_sessions(limit=1)) == 1


def test_list_evaluations(store):
    store.save_evaluation({"eval_id": "e1", "video": "a.mp4"})
    store.save_evaluation({"eval_id": "e2", "video": "b.mp4"})
    evals = store.list_evaluations()
    assert len(evals) == 2
    assert {e["eval_id"] for e in evals} == {"e1", "e2"}
