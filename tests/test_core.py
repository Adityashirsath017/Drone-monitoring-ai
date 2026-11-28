"""Tests for config loading, video input, tracker bookkeeping,
annotation, health diagnostics and the dashboard API (AT-01..AT-11
supporting tests). Model tests use the real v2 weights (AT-02/AT-04).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detection.detector import Detection, Detector, ModelError  # noqa: E402
from src.input.video_source import SourceError, VideoSource, parse_source  # noqa: E402
from src.tracking.tracker import Tracker  # noqa: E402
from src.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from src.utils.health import health_snapshot  # noqa: E402
from src.visualization.annotate import annotate  # noqa: E402


# ------------------------------------------------------------------ config
def test_config_loads_and_resolves_paths():
    cfg = load_config()
    assert cfg["model"]["conf"] == 0.35
    assert cfg["model"]["classes"] == ["drone", "bird", "clutter"]
    w = resolve_path(cfg, "model", "weights")
    assert w.exists(), f"weights missing: {w}"
    assert w.name == "yolo11s_swarm_v4_best.pt"  # swapped to v4 28 Nov 2026; v2 file kept on disk


def test_config_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")


# -------------------------------------------------------------- video input
def test_parse_source_kinds():
    assert parse_source("data/raw/demo_eo.mp4") == ("file", "data/raw/demo_eo.mp4")
    assert parse_source("camera:0") == ("camera", 0)
    assert parse_source("0") == ("camera", 0)
    assert parse_source("rtsp://x/y") == ("stream", "rtsp://x/y")
    with pytest.raises(SourceError):
        parse_source("camera:abc")


def test_video_source_metadata_and_frames():
    vs = VideoSource("data/raw/demo_eo.mp4")
    meta = vs.open()
    assert meta["width"] > 0 and meta["height"] > 0
    assert meta["fps"] > 0
    assert meta["frame_count"] == 1200
    ok, frame, idx, ts = vs.read()
    assert ok and frame is not None and idx == 0
    assert frame.shape[1] == meta["width"]
    vs.release()


def test_video_source_missing_file_error():
    vs = VideoSource("data/raw/no_such_video.mp4")
    with pytest.raises(SourceError, match="not found"):
        vs.open()


# ------------------------------------------------------------------ tracker
def _det(tid, cls=0, frame=0):
    return Detection(track_id=tid, class_id=cls,
                     class_name=["drone", "bird", "clutter"][cls],
                     conf=0.9, x1=10, y1=10, x2=50, y2=50,
                     xc=0.1, yc=0.1, w=0.05, h=0.05)


def test_tracker_lifecycle():
    tr = Tracker(lost_after_frames=5)
    tr.update([_det(1), _det(2)], frame_no=0)
    tr.update([_det(1)], frame_no=1)
    assert tr.max_simultaneous == 2
    assert tr.total_created == 2
    # track 2 is lost after 5 frames without a sighting
    for f in range(2, 8):
        tr.update([_det(1)], frame_no=f)
    assert tr.all_summaries()[1].status == "lost"
    assert tr.all_summaries()[0].frames_seen == 8


def test_tracker_ignores_untracked_detections():
    tr = Tracker()
    tr.update([_det(None)], frame_no=0)
    assert tr.total_created == 0


# --------------------------------------------------------------- annotation
def test_annotate_draws_boxes_and_labels():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = annotate(frame, [_det(3, cls=0)], frame_no=7, infer_ms=42.0)
    assert out.shape == frame.shape
    # a red drone box was drawn (BGR red channel present near the box)
    assert out[10:52, 10:52].sum() > 0
    assert not np.array_equal(out, frame)


def test_annotate_class_filter():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bird = Detection(track_id=4, class_id=1, class_name="bird", conf=0.9,
                     x1=100, y1=100, x2=150, y2=150,
                     xc=0.2, yc=0.2, w=0.05, h=0.05)
    out = annotate(frame, [_det(3, cls=0), bird], show_classes={"bird"})
    # drone box (red) must not be drawn at its location
    assert out[10, 10].tolist() == [0, 0, 0]
    # bird box (yellow, BGR 0,200,255) must be drawn at its location
    assert out[100, 100].tolist() == [0, 200, 255]


# ------------------------------------------------------------------- health
def test_health_snapshot_has_real_values():
    snap = health_snapshot(mongo_ping=lambda: True, model_status="loaded")
    assert snap["cpu_percent"] >= 0
    assert snap["memory"]["total_mb"] > 0
    assert snap["disk"]["free_gb"] > 0
    assert snap["mongodb"]["reachable"] is True
    assert snap["model"]["status"] == "loaded"


# ------------------------------------------------------------------ detector
def test_detector_loads_real_model_and_reports_classes():
    det = Detector("models/yolo11s_swarm_v2_best.pt")
    names = det.load()
    assert names == ["drone", "bird", "clutter"]
    assert det.is_loaded


def test_detector_missing_weights_error():
    det = Detector("models/no_such_weights.pt")
    with pytest.raises(ModelError, match="not found"):
        det.load()


def test_detector_predicts_on_real_frame():
    det = Detector("models/yolo11s_swarm_v2_best.pt", conf=0.35)
    det.load()
    vs = VideoSource("data/raw/demo_eo.mp4")
    vs.open()
    # GT drones first appear at frame 523 in demo_eo; seek there, then
    # read until a frame with a visible object (capped for speed).
    vs.seek(550)
    found = False
    for _ in range(60):
        ok, frame, _, _ = vs.read()
        assert ok
        dets = det.predict_frame(frame)
        assert isinstance(dets, list)
        for d in dets:
            assert d.class_name in ("drone", "bird", "clutter")
            assert 0.0 <= d.conf <= 1.0
            assert 0.0 <= d.xc <= 1.0 and 0.0 <= d.yc <= 1.0
        if dets:
            found = True
            break
    vs.release()
    assert found, "no detections on frames 550-610 of demo_eo.mp4"
    assert det.last_infer_ms > 0
