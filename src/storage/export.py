"""Export helpers for the drone-monitoring-ai MongoDB store.

Pure functions taking a :class:`MongoStore`: session data and evaluation
reports can be dumped to JSON or CSV for reports and offline analysis.
Uses only the standard library (``json`` / ``csv``); no pandas needed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .mongo_store import MongoStore

FRAME_CSV_COLUMNS = [
    "session_id",
    "frame_no",
    "timestamp_ms",
    "latency_ms",
    "track_id",
    "class",
    "class_id",
    "conf",
    "x1",
    "y1",
    "x2",
    "y2",
    "xc",
    "yc",
    "w",
    "h",
]

TRACK_CSV_COLUMNS = [
    "session_id",
    "track_id",
    "class",
    "class_id",
    "first_frame",
    "last_frame",
    "frames_seen",
    "max_conf",
    "mean_conf",
]

EVAL_CSV_COLUMNS = [
    "eval_id",
    "class",
    "precision",
    "recall",
    "f1",
    "tp",
    "fp",
    "fn",
]


def _to_jsonable(value):
    """Convert datetimes etc. so json.dump never fails on stored docs."""
    from datetime import date, datetime

    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def export_session_json(store: MongoStore, session_id: str, out_path) -> str:
    """Write {session, frame_results, tracks} as one JSON file."""
    session = store.get_session(session_id)
    if session is None:
        raise ValueError(f"Session not found: {session_id}")
    payload = {
        "session": _to_jsonable(session),
        "frame_results": _to_jsonable(store.get_frame_results(session_id)),
        "tracks": _to_jsonable(store.get_tracks(session_id)),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(out_path)


def export_session_csv(store: MongoStore, session_id: str, out_dir) -> tuple[str, str]:
    """Write frame_results.csv and tracks.csv; return both paths."""
    session = store.get_session(session_id)
    if session is None:
        raise ValueError(f"Session not found: {session_id}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_path = out_dir / "frame_results.csv"
    tracks_path = out_dir / "tracks.csv"

    with frames_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FRAME_CSV_COLUMNS)
        writer.writeheader()
        for frame in store.get_frame_results(session_id):
            for det in frame.get("detections") or []:
                writer.writerow(
                    {
                        "session_id": session_id,
                        "frame_no": frame.get("frame_no"),
                        "timestamp_ms": frame.get("timestamp_ms"),
                        "latency_ms": frame.get("latency_ms"),
                        "track_id": det.get("track_id"),
                        "class": det.get("class"),
                        "class_id": det.get("class_id"),
                        "conf": det.get("conf"),
                        "x1": det.get("x1"),
                        "y1": det.get("y1"),
                        "x2": det.get("x2"),
                        "y2": det.get("y2"),
                        "xc": det.get("xc"),
                        "yc": det.get("yc"),
                        "w": det.get("w"),
                        "h": det.get("h"),
                    }
                )

    with tracks_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRACK_CSV_COLUMNS)
        writer.writeheader()
        for track in store.get_tracks(session_id):
            writer.writerow(
                {col: track.get(col) for col in TRACK_CSV_COLUMNS}
            )

    return str(frames_path), str(tracks_path)


def export_evaluation_json(store: MongoStore, eval_id: str, out_path) -> str:
    """Write one evaluation report as JSON."""
    report = store.get_evaluation(eval_id)
    if report is None:
        raise ValueError(f"Evaluation not found: {eval_id}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(_to_jsonable(report), indent=2), encoding="utf-8"
    )
    return str(out_path)


def export_evaluation_csv(store: MongoStore, eval_id: str, out_path) -> str:
    """Write one row per class with precision/recall/f1/tp/fp/fn."""
    report = store.get_evaluation(eval_id)
    if report is None:
        raise ValueError(f"Evaluation not found: {eval_id}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_class = report.get("per_class") or {}
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EVAL_CSV_COLUMNS)
        writer.writeheader()
        for class_name, metrics in per_class.items():
            writer.writerow(
                {
                    "eval_id": eval_id,
                    "class": class_name,
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f1"),
                    "tp": metrics.get("tp"),
                    "fp": metrics.get("fp"),
                    "fn": metrics.get("fn"),
                }
            )
    return str(out_path)
