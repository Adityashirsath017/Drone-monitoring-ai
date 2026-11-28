"""Frame annotation for the operator display (FR-11, NFR-07, AD-01..AD-03).

Draws detection boxes, class labels, confidence, track IDs, threat
rank (AD-01) and the MOTHER flag (AD-03) on the frame, plus a small
"AI prediction" note so the display never implies certainty. Colours
are per class: drone red, bird yellow, clutter grey. The defended
point (threat reference) is marked with a green cross.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..detection.detector import Detection

COLORS = {0: (0, 0, 255), 1: (0, 200, 255), 2: (180, 180, 180)}  # BGR
DEFAULT_COLOR = (255, 255, 255)


def annotate(frame: np.ndarray, detections: list[Detection],
             frame_no: int = 0, infer_ms: float = 0.0,
             show_classes: set[str] | None = None,
             ranked: list[dict] | None = None,
             mother_id: int | None = None,
             defended: tuple[float, float] | None = None) -> np.ndarray:
    """Return a copy of the frame with detections drawn on it.

    Args:
        frame: BGR image.
        detections: detections for this frame.
        frame_no: frame index shown in the footer.
        infer_ms: inference latency shown in the footer.
        show_classes: if given, only detections whose class is in the
            set are drawn (FR-07 class display filtering).
        ranked: threat ranking dicts from src.threat.prioritise
            (AD-01); each carries track_id, threat, rank, is_drone.
        mother_id: track id flagged as predicted swarm leader (AD-03).
        defended: defended point in normalised coords, drawn as a cross.
    """
    out = frame.copy()
    h, w = out.shape[:2]
    threat_by_id = {t["track_id"]: t for t in (ranked or [])}
    # Draw the mother last so its "MOTHER" label is never painted
    # over by a neighbour's label in a tight cluster.
    ordered = sorted(
        detections,
        key=lambda d: 1 if (mother_id is not None
                            and d.track_id == mother_id) else 0)
    for det in ordered:
        if show_classes is not None and det.class_name not in show_classes:
            continue
        color = COLORS.get(det.class_id, DEFAULT_COLOR)
        cv2.rectangle(out, (int(det.x1), int(det.y1)),
                      (int(det.x2), int(det.y2)), color, 2)
        label = f"{det.class_name}"
        if det.track_id is not None:
            label += f" #{det.track_id}"
        label += f" {det.conf:.2f}"
        t = threat_by_id.get(det.track_id) if det.track_id is not None else None
        if t and t.get("is_drone"):
            label += f" T{t.get('threat', 0):.2f} R{t.get('rank', '-')}"
        if mother_id is not None and det.track_id == mother_id:
            label += " MOTHER"
            cv2.rectangle(out, (int(det.x1) - 3, int(det.y1) - 3),
                          (int(det.x2) + 3, int(det.y2) + 3), (0, 0, 255), 3)
        # Dark backing so the label stays readable when boxes overlap
        # in a tight cluster (the mother flag must stay visible).
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                       0.5, 2)
        lx, ly = int(det.x1), max(14, int(det.y1) - 6)
        cv2.rectangle(out, (lx - 2, ly - th - 4), (lx + tw + 2, ly + 4),
                      (0, 0, 0), -1)
        cv2.putText(out, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    if defended is not None:
        dx, dy = int(defended[0] * w), int(defended[1] * h)
        cv2.drawMarker(out, (dx, dy), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(out, "DEFENDED POINT", (dx + 14, dy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    drones = [t for t in (ranked or []) if t.get("is_drone")][:5]
    y = 46
    for t in drones:
        txt = (f"#{t['track_id']} threat {t['threat']:.2f} "
               f"TTR {t.get('time_to_reach_s')}s"
               + (" MOTHER" if t["track_id"] == mother_id else ""))
        cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 255) if t.get("rank") == 1 else (255, 255, 255), 2)
        y += 22
    cv2.putText(out, "AI prediction - verify before acting",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(out, f"frame {frame_no}  infer {infer_ms:.0f} ms",
                (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    return out
