"""Tests for the offline evaluation module (src/evaluation/evaluate.py).

IoU unit tests are pure and fast. The end-to-end tests run the real
model on the real demo video, capped to 60 frames each (several
minutes on this shared-CPU VM: measured ~2-5 s/frame).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.evaluate import evaluate, iou
from src.utils.config import PROJECT_ROOT

REQUIRED_KEYS = {
    "video", "gt_path", "model_path", "frames_evaluated", "duration_s",
    "conf", "iou_threshold", "per_class", "false_alarm_rate_per_min",
    "bird_called_drone", "clutter_called_drone", "latency", "tracking",
    "created_at",
}
LATENCY_KEYS = {"infer_ms_mean", "infer_ms_p95", "fps_mean", "wall_clock_fps"}
TRACKING_KEYS = {"max_simultaneous_drone_tracks", "gt_drone_tracks_seen",
                 "id_switches", "mean_pred_track_lifetime_frames"}
PER_CLASS_KEYS = {"precision", "recall", "f1", "tp", "fp", "fn"}


def _box(xc=0.5, yc=0.5, w=0.2, h=0.2):
    return {"xc": xc, "yc": yc, "w": w, "h": h}


# ---------------------------------------------------------------- IoU
def test_iou_identical_boxes_is_one():
    assert iou(_box(), _box()) == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    assert iou(_box(0.1, 0.5), _box(0.9, 0.5)) == 0.0


def test_iou_half_overlap_is_about_one_third():
    # Two 0.2-wide boxes whose centres are 0.1 apart: overlap 0.1 wide,
    # intersection 0.1*0.2, union 2*0.04 - 0.02 -> IoU = 0.02/0.06 = 1/3.
    assert iou(_box(0.45, 0.5), _box(0.55, 0.5)) == pytest.approx(1 / 3, abs=1e-6)


def test_iou_accepts_x_y_keys():
    assert iou({"x": 0.5, "y": 0.5, "w": 0.2, "h": 0.2}, _box()) == pytest.approx(1.0)


def test_iou_zero_area_box_is_zero():
    assert iou({"xc": 0.5, "yc": 0.5, "w": 0.0, "h": 0.2}, _box()) == 0.0


# ------------------------------------------------------- end to end
def test_evaluate_demo_eo_first_60_frames(tmp_path):
    out_dir = tmp_path / "eval"
    result = evaluate(
        video=PROJECT_ROOT / "data" / "raw" / "demo_eo.mp4",
        gt_path=PROJECT_ROOT / "data" / "annotations" / "demo_eo_gt.json",
        weights=PROJECT_ROOT / "models" / "yolo11s_swarm_v2_best.pt",
        conf=0.35,
        out_dir=out_dir,
        max_frames=60,
    )
    assert REQUIRED_KEYS <= set(result)
    assert result["frames_evaluated"] == 60
    assert result["duration_s"] == pytest.approx(60 / 20, abs=0.01)
    assert set(result["latency"]) == LATENCY_KEYS
    assert set(result["tracking"]) == TRACKING_KEYS
    assert {"drone", "bird", "clutter"} <= set(result["per_class"])
    for stats in result["per_class"].values():
        assert PER_CLASS_KEYS <= set(stats)
        assert 0.0 <= stats["precision"] <= 1.0
        assert 0.0 <= stats["recall"] <= 1.0
        assert 0.0 <= stats["f1"] <= 1.0
        assert stats["tp"] >= 0 and stats["fp"] >= 0 and stats["fn"] >= 0
    assert result["latency"]["infer_ms_mean"] > 0
    assert result["latency"]["infer_ms_p95"] >= result["latency"]["infer_ms_mean"]
    assert result["false_alarm_rate_per_min"] >= 0
    assert result["bird_called_drone"] >= 0
    assert result["clutter_called_drone"] >= 0

    results_file = out_dir / "results.json"
    assert results_file.exists()
    assert json.loads(results_file.read_text()) == result


def test_evaluate_demo_eo_frames_with_ground_truth(tmp_path):
    """Matching really exercised: frames 500-559 of demo_eo carry GT
    (first GT appears at frame 428, first drone GT at 523), so TP/FN
    must reconcile exactly against the GT file. Slow on CPU (~5 min);
    this is the one test that proves matching works."""
    gt = json.loads((PROJECT_ROOT / "data" / "annotations"
                     / "demo_eo_gt.json").read_text())
    gt_drones = sum(1 for f in range(500, 560)
                    for b in gt["gt"].get(str(f), []) if b["cls"] == 0)
    gt_clutter = sum(1 for f in range(500, 560)
                     for b in gt["gt"].get(str(f), []) if b["cls"] == 2)
    assert gt_drones > 0 and gt_clutter > 0

    result = evaluate(
        video=PROJECT_ROOT / "data" / "raw" / "demo_eo.mp4",
        gt_path=PROJECT_ROOT / "data" / "annotations" / "demo_eo_gt.json",
        weights=PROJECT_ROOT / "models" / "yolo11s_swarm_v2_best.pt",
        conf=0.35,
        out_dir=tmp_path / "eval",
        max_frames=60,
        start_frame=500,
    )
    assert result["frames_evaluated"] == 60
    drone = result["per_class"]["drone"]
    assert drone["tp"] + drone["fn"] == gt_drones
    assert drone["tp"] > 0  # the model really detected drones
    clutter = result["per_class"]["clutter"]
    assert clutter["tp"] + clutter["fn"] == gt_clutter
    assert clutter["tp"] > 0
    assert result["tracking"]["gt_drone_tracks_seen"] >= 1
    assert (tmp_path / "eval" / "results.json").exists()


def test_evaluate_missing_video_raises(tmp_path):
    with pytest.raises(RuntimeError, match="cannot open video"):
        evaluate(
            video=PROJECT_ROOT / "data" / "raw" / "does_not_exist.mp4",
            gt_path=PROJECT_ROOT / "data" / "annotations" / "demo_eo_gt.json",
            weights=PROJECT_ROOT / "models" / "yolo11s_swarm_v2_best.pt",
            out_dir=tmp_path / "eval",
            max_frames=1,
        )
