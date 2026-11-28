"""Tests for the export helpers against the real local mongod."""

import csv
import json
from pathlib import Path

import pytest

from src.storage.export import (
    export_evaluation_csv,
    export_evaluation_json,
    export_session_csv,
    export_session_json,
)
from src.storage.mongo_store import MongoStore

URI = "mongodb://127.0.0.1:27017"
DB = "drone_monitoring_test"


@pytest.fixture()
def store():
    s = MongoStore(uri=URI, db_name=DB)
    s.client.drop_database(DB)
    s._ensure_indexes()
    yield s
    s.client.drop_database(DB)
    s.close()


def _seed_session(store, session_id="sess-exp"):
    store.create_session(
        {
            "session_id": session_id,
            "source": "demo_eo.mp4",
            "source_type": "file",
            "model_name": "yolo11s",
            "config": {"conf": 0.25, "iou": 0.45, "tracker": "bytetrack",
                       "imgsz": 640, "classes": [0, 1, 2]},
        }
    )
    det = {
        "track_id": 1, "class": "drone", "class_id": 0, "conf": 0.9,
        "x1": 10, "y1": 20, "x2": 110, "y2": 120,
        "xc": 0.09, "yc": 0.11, "w": 0.16, "h": 0.16,
    }
    store.add_frame_results(session_id, 0, 0.0, 12.5, [det])
    det2 = dict(det)
    det2.update(track_id=2, class_id=1, conf=0.7)
    det2["class"] = "bird"
    store.add_frame_results(
        session_id, 1, 33.0, 11.0,
        [dict(det, track_id=1, conf=0.92), det2],
    )
    store.upsert_track(session_id, 1, 0, "drone", 0, 0.9)
    store.upsert_track(session_id, 1, 0, "drone", 1, 0.92)
    store.upsert_track(session_id, 2, 1, "bird", 1, 0.7)
    store.finish_session(session_id, {"fps_mean": 30.0,
                                      "detections_total": 3})
    return session_id


def _seed_evaluation(store, eval_id="eval-exp"):
    store.save_evaluation(
        {
            "eval_id": eval_id,
            "video": "demo_eo.mp4",
            "gt_path": "data/annotations/demo_eo_gt.json",
            "model_path": "models/yolo11s.pt",
            "conf": 0.25,
            "iou_threshold": 0.45,
            "frames_evaluated": 300,
            "per_class": {
                "drone": {"precision": 0.9, "recall": 0.8, "f1": 0.85,
                          "tp": 80, "fp": 9, "fn": 20},
                "bird": {"precision": 0.7, "recall": 0.6, "f1": 0.65,
                         "tp": 30, "fp": 13, "fn": 20},
            },
        }
    )
    return eval_id


def test_export_session_json(store, tmp_path):
    sid = _seed_session(store)
    out = export_session_json(store, sid, tmp_path / "sub" / "session.json")
    data = json.loads(Path(out).read_text())
    assert data["session"]["session_id"] == sid
    assert data["session"]["status"] == "completed"
    assert len(data["frame_results"]) == 2
    assert len(data["tracks"]) == 2
    assert data["frame_results"][1]["detections"][1]["class"] == "bird"
    assert data["tracks"][0]["frames_seen"] == 2


def test_export_session_json_missing(store, tmp_path):
    with pytest.raises(ValueError):
        export_session_json(store, "nope", tmp_path / "x.json")


def test_export_session_csv(store, tmp_path):
    sid = _seed_session(store)
    frames_csv, tracks_csv = export_session_csv(store, sid, tmp_path / "csv")
    with Path(frames_csv).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3  # 1 detection in frame 0, 2 in frame 1
    assert list(rows[0].keys()) == [
        "session_id", "frame_no", "timestamp_ms", "latency_ms",
        "track_id", "class", "class_id", "conf",
        "x1", "y1", "x2", "y2", "xc", "yc", "w", "h",
    ]
    assert rows[0]["class"] == "drone"
    assert rows[0]["conf"] == "0.9"
    assert rows[2]["class"] == "bird"
    with Path(tracks_csv).open(newline="") as fh:
        trows = list(csv.DictReader(fh))
    assert len(trows) == 2
    assert list(trows[0].keys()) == [
        "session_id", "track_id", "class", "class_id",
        "first_frame", "last_frame", "frames_seen", "max_conf", "mean_conf",
    ]
    assert trows[0]["frames_seen"] == "2"
    assert trows[0]["track_id"] == "1"


def test_export_session_csv_missing(store, tmp_path):
    with pytest.raises(ValueError):
        export_session_csv(store, "nope", tmp_path / "csv")


def test_export_evaluation_json(store, tmp_path):
    eid = _seed_evaluation(store)
    out = export_evaluation_json(store, eid, tmp_path / "eval.json")
    data = json.loads(Path(out).read_text())
    assert data["eval_id"] == eid
    assert data["per_class"]["drone"]["tp"] == 80


def test_export_evaluation_json_missing(store, tmp_path):
    with pytest.raises(ValueError):
        export_evaluation_json(store, "nope", tmp_path / "x.json")


def test_export_evaluation_csv(store, tmp_path):
    eid = _seed_evaluation(store)
    out = export_evaluation_csv(store, eid, tmp_path / "eval.csv")
    with Path(out).open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert list(rows[0].keys()) == [
        "eval_id", "class", "precision", "recall", "f1", "tp", "fp", "fn",
    ]
    by_class = {r["class"]: r for r in rows}
    assert by_class["drone"]["f1"] == "0.85"
    assert by_class["bird"]["tp"] == "30"


def test_export_evaluation_csv_missing(store, tmp_path):
    with pytest.raises(ValueError):
        export_evaluation_csv(store, "nope", tmp_path / "x.csv")
