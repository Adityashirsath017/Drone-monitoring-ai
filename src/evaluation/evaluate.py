"""Offline evaluation of the detection + tracking pipeline.

Runs the real model over a labelled test video (per-frame ground truth
JSON) and measures REAL numbers: per-class precision / recall / F1
(drone, bird, clutter), false alarm rate, bird/clutter confusion,
inference latency, and track continuity (ID switches, track lifetime,
GT track coverage).

Metric definitions follow the proven reference evaluator in the
drone-swarm-eoir project (eval/evaluate.py): per-frame greedy
best-IoU matching, each ground-truth box matched at most once.

No threat scoring, no mother-drone logic, no cueing anywhere here.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..detection.detector import Detector
from ..tracking.tracker import Tracker
from ..utils.config import PROJECT_ROOT

# Canonical class ids, matching the ground-truth files and config.yaml.
CLASS_NAMES = ["drone", "bird", "clutter"]


def _cx(box: dict) -> float:
    return float(box["xc"]) if "xc" in box else float(box["x"])


def _cy(box: dict) -> float:
    return float(box["yc"]) if "yc" in box else float(box["y"])


def iou(a: dict, b: dict) -> float:
    """IoU of two normalised centre boxes.

    Accepts ``xc``/``yc`` or ``x``/``y`` centre keys, with ``w``/``h``.
    Returns 0.0 when either box has no area or they do not overlap.
    """
    ax1, ay1 = _cx(a) - float(a["w"]) / 2, _cy(a) - float(a["h"]) / 2
    ax2, ay2 = _cx(a) + float(a["w"]) / 2, _cy(a) + float(a["h"]) / 2
    bx1, by1 = _cx(b) - float(b["w"]) / 2, _cy(b) - float(b["h"]) / 2
    bx2, by2 = _cx(b) + float(b["w"]) / 2, _cy(b) + float(b["h"]) / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = float(a["w"]) * float(a["h"]) + float(b["w"]) * float(b["h"]) - inter
    return inter / union if union > 0 else 0.0


def _resolve(path: str | Path) -> Path:
    """Resolve a path: absolute as-is, else relative to the cwd if it
    exists there, else relative to the project root."""
    p = Path(str(path))
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (PROJECT_ROOT / p).resolve()


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate(video: str | Path, gt_path: str | Path, weights: str | Path,
             conf: float = 0.35, iou_threshold: float = 0.5,
             out_dir: str | Path = "runs/eval", store=None,
             classes: list[str] | None = None,
             max_frames: int | None = None,
             start_frame: int = 0) -> dict:
    """Evaluate the detector on a labelled video.

    Args:
        video: path to the test video.
        gt_path: path to the ground-truth JSON (``{"fps", "w", "h",
            "gt": {"<frame_no>": [{x, y, w, h, cls, track_id}]}}``,
            normalised centre coords, cls 0=drone, 1=bird, 2=clutter).
        weights: path to the .pt model weights.
        conf: detection confidence threshold.
        iou_threshold: minimum IoU for a predicted box to match a GT box.
        out_dir: directory the ``results.json`` report is written to.
        store: optional MongoStore-like object with
            ``save_evaluation(report) -> str``; when given, the report
            is saved and the returned id is added as ``eval_id``.
        classes: ordered class names; defaults to drone/bird/clutter.
        max_frames: cap on frames evaluated (None = whole video).
        start_frame: first video frame to evaluate (0-based). GT frame
            numbers align with video frame numbers, so evaluation
            starts at this frame in both. Useful when the early frames
            of a video carry no ground truth.

    Returns:
        A plain JSON-serialisable dict (also written to
        ``<out_dir>/results.json``).
    Raises:
        RuntimeError: the video cannot be opened.
        FileNotFoundError: the ground-truth file does not exist.
        ModelError: the model weights cannot be loaded.
    """
    video_path = _resolve(video)
    gt_file = _resolve(gt_path)
    out_path = _resolve(out_dir)
    if not gt_file.exists():
        raise FileNotFoundError(f"ground-truth file not found: {gt_file}")
    gt = json.loads(gt_file.read_text(encoding="utf-8"))
    gt_frames: dict[str, list[dict]] = gt.get("gt", {})
    fps = float(gt.get("fps") or 0)

    detector = Detector(weights, conf=conf, classes=classes)
    class_names = detector.load()
    tracker = Tracker()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    if not fps:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 20.0
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Per-class tallies, keyed by class id.
    tp: dict[int, int] = defaultdict(int)
    fp: dict[int, int] = defaultdict(int)
    fn: dict[int, int] = defaultdict(int)
    seen_classes: set[int] = set()
    for boxes in gt_frames.values():
        for box in boxes:
            seen_classes.add(int(box["cls"]))

    bird_called_drone = 0
    clutter_called_drone = 0
    infer_ms: list[float] = []
    max_simultaneous_drone = 0
    id_history: dict[int, set[int]] = defaultdict(set)  # gt drone track -> pred ids
    gt_drone_tracks_seen: set[int] = set()

    frame_no = int(start_frame)
    n_frames = 0
    t_start = time.perf_counter()
    try:
        while True:
            if max_frames is not None and n_frames >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            detections = detector.track_frame(frame)
            infer_ms.append(float(detector.last_infer_ms))
            tracker.update(detections, frame_no)
            n_frames += 1

            gt_boxes = gt_frames.get(str(frame_no), [])
            gt_by_class: dict[int, list[dict]] = defaultdict(list)
            for box in gt_boxes:
                gt_by_class[int(box["cls"])].append(box)
            preds_by_class: dict[int, list] = defaultdict(list)
            for det in detections:
                preds_by_class[det.class_id].append(det)
                seen_classes.add(det.class_id)

            # Greedy best-IoU matching, per class, each GT matched once.
            matched_per_class: dict[int, set[int]] = {}
            for cls, preds in preds_by_class.items():
                gts = gt_by_class.get(cls, [])
                matched_gt: set[int] = set()
                for pred in preds:
                    pred_box = {"xc": pred.xc, "yc": pred.yc,
                                "w": pred.w, "h": pred.h}
                    best, best_iou = None, 0.0
                    for gi, g in enumerate(gts):
                        if gi in matched_gt:
                            continue
                        v = iou(pred_box, g)
                        if v > best_iou:
                            best, best_iou = gi, v
                    if best is not None and best_iou >= iou_threshold:
                        tp[cls] += 1
                        matched_gt.add(best)
                        if cls == 0 and pred.track_id is not None:
                            gid = gts[best].get("track_id")
                            if gid is not None:
                                gt_drone_tracks_seen.add(int(gid))
                                id_history[int(gid)].add(int(pred.track_id))
                    else:
                        fp[cls] += 1
                        # Drone prediction that missed: was it a bird
                        # or clutter box mislabelled as a drone?
                        if cls == 0:
                            for other in gt_boxes:
                                if int(other["cls"]) == 0:
                                    continue
                                if iou(pred_box, other) >= iou_threshold:
                                    if int(other["cls"]) == 1:
                                        bird_called_drone += 1
                                    elif int(other["cls"]) == 2:
                                        clutter_called_drone += 1
                                    break
                matched_per_class[cls] = matched_gt
            # False negatives: every GT box not matched, including in
            # frames where this class had no predictions at all.
            for cls, gts in gt_by_class.items():
                fn[cls] += len(gts) - len(matched_per_class.get(cls, set()))

            drone_ids = {int(d.track_id) for d in detections
                         if d.class_id == 0 and d.track_id is not None}
            max_simultaneous_drone = max(max_simultaneous_drone, len(drone_ids))
            frame_no += 1
    finally:
        cap.release()
    wall_s = time.perf_counter() - t_start

    duration_s = n_frames / fps if fps else 0.0
    duration_min = duration_s / 60.0
    infer_arr = np.array(infer_ms, dtype=float) if infer_ms else np.array([0.0])
    infer_mean = float(np.mean(infer_arr))
    infer_p95 = float(np.percentile(infer_arr, 95))
    id_switches = sum(len(v) - 1 for v in id_history.values() if len(v) > 1)
    drone_summaries = [s for s in tracker.all_summaries()
                       if s.class_id == 0]
    mean_lifetime = (float(np.mean([s.frames_seen for s in drone_summaries]))
                     if drone_summaries else 0.0)

    per_class: dict[str, dict] = {}
    for cls in sorted(seen_classes):
        name = class_names[cls] if 0 <= cls < len(class_names) else f"class_{cls}"
        per_class[name] = _prf(tp[cls], fp[cls], fn[cls])
    # Always report the three canonical classes, even with zero counts.
    for idx, name in enumerate(CLASS_NAMES):
        if name not in per_class:
            per_class[name] = _prf(tp[idx], fp[idx], fn[idx])

    result: dict = {
        "video": str(video_path),
        "gt_path": str(gt_file),
        "model_path": str(detector.weights),
        "frames_evaluated": n_frames,
        "duration_s": round(duration_s, 2),
        "conf": float(conf),
        "iou_threshold": float(iou_threshold),
        "per_class": per_class,
        "false_alarm_rate_per_min": round(
            fp[0] / duration_min, 2) if duration_min else 0.0,
        "bird_called_drone": bird_called_drone,
        "clutter_called_drone": clutter_called_drone,
        "latency": {
            "infer_ms_mean": round(infer_mean, 2),
            "infer_ms_p95": round(infer_p95, 2),
            "fps_mean": round(1000.0 / infer_mean, 2) if infer_mean > 0 else 0.0,
            "wall_clock_fps": round(n_frames / wall_s, 2) if wall_s else 0.0,
        },
        "tracking": {
            "max_simultaneous_drone_tracks": max_simultaneous_drone,
            "gt_drone_tracks_seen": len(gt_drone_tracks_seen),
            "id_switches": id_switches,
            "mean_pred_track_lifetime_frames": round(mean_lifetime, 1),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if store is not None:
        result["eval_id"] = store.save_evaluation(result)

    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    return result
