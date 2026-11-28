"""YOLO-family detection + ByteTrack visual tracking (FR-05..FR-10).

The detector wraps an Ultralytics YOLO model. Tracking uses the
Ultralytics built-in ByteTrack tracker (``model.track``), which
maintains a persistent visual ID per object across frames.

Detections are plain dataclasses so the rest of the system never
depends on Ultralytics internals.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..utils.config import PROJECT_ROOT


class ModelError(RuntimeError):
    """Raised when the detection model cannot be loaded or run."""


@dataclass
class Detection:
    """One detected object in one frame (FR-06)."""

    track_id: int | None
    class_id: int
    class_name: str
    conf: float
    # Pixel bounding box.
    x1: float
    y1: float
    x2: float
    y2: float
    # Normalised centre box (0..1), as used by ground-truth files.
    xc: float
    yc: float
    w: float
    h: float

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class": self.class_name,
            "conf": round(float(self.conf), 4),
            "x1": round(float(self.x1), 1),
            "y1": round(float(self.y1), 1),
            "x2": round(float(self.x2), 1),
            "y2": round(float(self.y2), 1),
            "xc": round(float(self.xc), 4),
            "yc": round(float(self.yc), 4),
            "w": round(float(self.w), 4),
            "h": round(float(self.h), 4),
        }


class Detector:
    """YOLO detector with ByteTrack tracking.

    Args:
        weights: path to a .pt weights file (relative to project root
            unless absolute).
        conf: detection confidence threshold (FR-08).
        iou: NMS IoU threshold.
        tracker: Ultralytics tracker config, e.g. "bytetrack.yaml".
        imgsz: inference image size.
        classes: ordered class names; index = class id.
    """

    def __init__(self, weights: str | Path, conf: float = 0.35,
                 iou: float = 0.45, tracker: str = "bytetrack.yaml",
                 imgsz: int = 640,
                 classes: list[str] | None = None):
        self.weights = Path(str(weights))
        if not self.weights.is_absolute():
            self.weights = PROJECT_ROOT / self.weights
        self.conf = float(conf)
        self.iou = float(iou)
        self.tracker = tracker
        self.imgsz = int(imgsz)
        self.classes = list(classes) if classes else ["drone", "bird", "clutter"]
        self.model = None
        self.last_infer_ms = 0.0

    # ------------------------------------------------------------ lifecycle
    def load(self) -> list[str]:
        """Load the model. Returns the class names. Raises ModelError."""
        if not self.weights.exists():
            raise ModelError(
                f"model weights not found: {self.weights}. "
                "Check 'model.weights' in configs/config.yaml. "
                "To use the v4 weights later, set it to "
                "models/yolo11s_swarm_v4_best.pt"
            )
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights))
        except Exception as exc:  # noqa: BLE001 - surface as a clear error
            raise ModelError(f"failed to load model {self.weights}: {exc}") from exc
        names = getattr(self.model, "names", None) or {}
        if isinstance(names, dict) and names:
            ordered = [names[i] for i in sorted(names)]
            if ordered:
                self.classes = ordered
        return list(self.classes)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def set_conf(self, conf: float) -> None:
        if not 0.0 < float(conf) < 1.0:
            raise ValueError("confidence threshold must be between 0 and 1")
        self.conf = float(conf)

    # ------------------------------------------------------------ inference
    def track_frame(self, frame: np.ndarray) -> list[Detection]:
        """Detect + track one frame; returns detections with track IDs.

        Raises ModelError if the model is not loaded, RuntimeError on
        inference failure.
        """
        if self.model is None:
            raise ModelError("model is not loaded; call load() first")
        t0 = time.perf_counter()
        try:
            results = self.model.track(
                frame, persist=True, conf=self.conf, iou=self.iou,
                tracker=self.tracker, imgsz=self.imgsz, verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"inference failed: {exc}") from exc
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        r = results[0]
        out: list[Detection] = []
        if r.boxes is None or len(r.boxes) == 0:
            return out
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else None
        xyxy = r.boxes.xyxy.cpu().numpy()
        xywhn = r.boxes.xywhn.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        h, w = frame.shape[:2]
        for i, (box, nbox, cls, conf) in enumerate(zip(xyxy, xywhn, clss, confs)):
            tid = int(ids[i]) if ids is not None else None
            name = self.classes[int(cls)] if 0 <= int(cls) < len(self.classes) else "?"
            out.append(Detection(
                track_id=tid, class_id=int(cls), class_name=name,
                conf=float(conf),
                x1=float(box[0]), y1=float(box[1]),
                x2=float(box[2]), y2=float(box[3]),
                xc=float(nbox[0]), yc=float(nbox[1]),
                w=float(nbox[2]), h=float(nbox[3]),
            ))
        return out

    def predict_frame(self, frame: np.ndarray) -> list[Detection]:
        """Detect one frame without tracking (track_id is None)."""
        if self.model is None:
            raise ModelError("model is not loaded; call load() first")
        t0 = time.perf_counter()
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False,
        )
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        r = results[0]
        out: list[Detection] = []
        if r.boxes is None or len(r.boxes) == 0:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        xywhn = r.boxes.xywhn.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        for box, nbox, cls, conf in zip(xyxy, xywhn, clss, confs):
            name = self.classes[int(cls)] if 0 <= int(cls) < len(self.classes) else "?"
            out.append(Detection(
                track_id=None, class_id=int(cls), class_name=name,
                conf=float(conf),
                x1=float(box[0]), y1=float(box[1]),
                x2=float(box[2]), y2=float(box[3]),
                xc=float(nbox[0]), yc=float(nbox[1]),
                w=float(nbox[2]), h=float(nbox[3]),
            ))
        return out
