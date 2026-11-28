#!/usr/bin/env python3
"""CLI for offline evaluation of the drone detection + tracking pipeline.

Runs the real model over a labelled test video and prints the result
JSON (also written to <out>/results.json).

Works from any working directory: all relative paths resolve against
the project root.

Usage:
    python scripts/evaluate.py --video data/raw/demo_eo.mp4 \
        --gt data/annotations/demo_eo_gt.json
    python scripts/evaluate.py --video data/raw/demo_test_ir.mp4 \
        --gt data/annotations/demo_test_ir_gt.json --mongo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate import evaluate  # noqa: E402
from src.utils.config import PROJECT_ROOT as _ROOT  # noqa: E402  (same root)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", default="data/raw/demo_eo.mp4",
                    help="test video (default: data/raw/demo_eo.mp4)")
    ap.add_argument("--gt", default="data/annotations/demo_eo_gt.json",
                    help="ground-truth JSON (default: data/annotations/demo_eo_gt.json)")
    ap.add_argument("--weights", default="models/yolo11s_swarm_v2_best.pt",
                    help="model weights (default: models/yolo11s_swarm_v2_best.pt)")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="detection confidence threshold (default: 0.35)")
    ap.add_argument("--iou", type=float, default=0.5, dest="iou_threshold",
                    help="IoU match threshold (default: 0.5)")
    ap.add_argument("--out", default="runs/eval",
                    help="output directory for results.json (default: runs/eval)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="evaluate only the first N frames")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="first video frame to evaluate (default: 0)")
    ap.add_argument("--mongo", action="store_true",
                    help="also save the report to MongoDB using "
                         "configs/config.yaml mongo settings")
    args = ap.parse_args()

    store = None
    if args.mongo:
        try:
            from src.storage.mongo_store import MongoStore
            from src.utils.config import get, load_config
        except ImportError as exc:
            print(f"error: --mongo needs src.storage.mongo_store: {exc}",
                  file=sys.stderr)
            return 1
        config = load_config()
        store = MongoStore(get(config, "mongo", "uri", default="mongodb://127.0.0.1:27017"),
                           get(config, "mongo", "db", default="drone_monitoring"))

    result = evaluate(
        video=args.video,
        gt_path=args.gt,
        weights=args.weights,
        conf=args.conf,
        iou_threshold=args.iou_threshold,
        out_dir=args.out,
        store=store,
        max_frames=args.max_frames,
        start_frame=args.start_frame,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
