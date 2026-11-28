"""Offline video processing (SRS 8.1, AT-04/AT-05).

Runs detection + ByteTrack tracking + threat ranking + mother-drone
scoring over a recorded video and writes:
  <out>/annotated.mp4   annotated video (boxes, labels, track IDs)
  <out>/tracks.jsonl     one JSON object per frame (detections, tracks)
  <out>/summary.json     session summary with measured metrics

Usage:
    python scripts/run_offline.py --video data/raw/demo_eo.mp4 --out runs/demo_eo
    python scripts/run_offline.py --video data/raw/demo_test_ir.mp4 --out runs/demo_ir --max-frames 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cueing.cue import CuePublisher  # noqa: E402
from src.detection.detector import Detector  # noqa: E402
from src.input.video_source import VideoSource  # noqa: E402
from src.mother.mother import VideoTrack, score_mother  # noqa: E402
from src.threat.prioritise import TrackState, rank_tracks  # noqa: E402
from src.tracking.tracker import Tracker  # noqa: E402
from src.utils.config import get, load_config, resolve_path  # noqa: E402
from src.visualization.annotate import annotate  # noqa: E402


def run_offline(video: str, out_dir: str | Path, config: dict,
                max_frames: int | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights = resolve_path(config, "model", "weights")
    detector = Detector(
        weights,
        conf=get(config, "model", "conf", default=0.35),
        iou=get(config, "model", "iou", default=0.45),
        tracker=get(config, "model", "tracker", default="bytetrack.yaml"),
        imgsz=get(config, "model", "imgsz", default=640),
        classes=get(config, "model", "classes", default=None),
    )
    detector.load()
    tracker = Tracker()
    defended = get(config, "threat", "defended_point", default=[0.5, 0.85])
    defended = (float(defended[0]), float(defended[1]))
    mother_every = int(get(config, "mother", "refresh_frames", default=30))
    mother_threshold = float(get(config, "mother", "threshold", default=0.55))
    cue_pub = CuePublisher(out / "cues")
    source = VideoSource(video)
    meta = source.open()
    fps = meta["fps"]
    writer = cv2.VideoWriter(
        str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (meta["width"], meta["height"]))
    latencies: list[float] = []
    prev_pos: dict[int, tuple[float, float]] = {}
    video_tracks: dict[int, VideoTrack] = {}
    mother_id: int | None = None
    mother_conf = 0.0
    n_frames = 0
    n_dets = 0
    t_start = time.perf_counter()
    log = open(out / "tracks.jsonl", "w")
    try:
        while True:
            ok, frame, frame_no, ts_ms = source.read()
            if not ok:
                break
            if max_frames is not None and frame_no >= max_frames:
                break
            dets = detector.track_frame(frame)
            tracker.update(dets, frame_no)
            infer_ms = detector.last_infer_ms
            latencies.append(infer_ms)
            states: list[TrackState] = []
            dt = 1.0 / max(fps, 1.0)
            for d in dets:
                if d.track_id is None:
                    continue
                px, py = prev_pos.get(d.track_id, (d.xc, d.yc))
                vx = (d.xc - px) / dt
                vy = (d.yc - py) / dt
                prev_pos[d.track_id] = (d.xc, d.yc)
                states.append(TrackState(
                    track_id=d.track_id, cls=d.class_id, x=d.xc, y=d.yc,
                    w=d.w, h=d.h, vx=vx, vy=vy,
                    speed=float(np.hypot(vx, vy)), conf=d.conf,
                    age_frames=frame_no))
                if d.class_id == 0:
                    vt = video_tracks.setdefault(d.track_id, VideoTrack(d.track_id))
                    vt.add(d.xc, d.yc, d.w, d.h, d.conf, vx, vy, frame_no=frame_no)
            ranked = rank_tracks(states, defended)
            if frame_no % mother_every == 0:
                res = score_mother(list(video_tracks.values()), threshold=mother_threshold)
                mother_id = res["mother_id"]
                mother_conf = res["confidence"]
            annotated = annotate(frame, dets, frame_no, infer_ms,
                                 ranked=ranked, mother_id=mother_id,
                                 defended=defended)
            writer.write(annotated)
            threat_by_id = {t["track_id"]: t for t in ranked}
            rec = {
                "frame": frame_no,
                "timestamp_ms": round(ts_ms, 1),
                "infer_ms": round(infer_ms, 2),
                "detections": [d.as_dict() for d in dets],
                "tracks": ranked,
                "mother_id": mother_id,
                "mother_conf": mother_conf,
            }
            log.write(json.dumps(rec) + "\n")
            n_frames += 1
            n_dets += len(dets)
    finally:
        source.release()
        writer.release()
        log.close()
        cue_pub.close()
    wall_s = time.perf_counter() - t_start
    lat = np.array(latencies) if latencies else np.array([0.0])
    summary = {
        "video": str(video),
        "frames": n_frames,
        "detections": n_dets,
        "duration_s": round(n_frames / fps, 2) if fps else 0.0,
        "wall_s": round(wall_s, 2),
        "infer_ms_mean": round(float(np.mean(lat)), 2),
        "infer_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "fps_mean": round(1000.0 / float(np.mean(lat)), 2) if np.mean(lat) > 0 else 0.0,
        "wall_clock_fps": round(n_frames / wall_s, 2) if wall_s else 0.0,
        "max_simultaneous_drone_tracks": tracker.max_simultaneous,
        "tracks_created": tracker.total_created,
        "mother_id": mother_id,
        "mother_conf": mother_conf,
        "model": str(weights),
        "conf": detector.conf,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Drone Monitoring AI - offline video run")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="runs/offline")
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    config = load_config(args.config)
    print(json.dumps(run_offline(args.video, args.out, config, args.max_frames),
                     indent=2))


if __name__ == "__main__":
    main()
