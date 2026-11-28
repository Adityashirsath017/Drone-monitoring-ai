"""Visual track lifecycle bookkeeping on top of ByteTrack IDs (FR-09/FR-10).

ByteTrack (invoked through the detector's ``model.track``) assigns the
visual IDs; this class records when each track was created, how long it
was seen, when it was lost, and the maximum number of simultaneous
tracks. A track is 'lost' after ``lost_after_frames`` without a
detection and 'ended' when the session finishes.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..detection.detector import Detection


@dataclass
class TrackSummary:
    """Lifecycle summary for one visual track (FR-10)."""

    track_id: int
    class_id: int
    class_name: str
    first_frame: int
    last_frame: int
    frames_seen: int
    max_conf: float
    mean_conf: float
    status: str = "active"  # active | lost | ended

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class": self.class_name,
            "class_id": self.class_id,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "frames_seen": self.frames_seen,
            "max_conf": round(float(self.max_conf), 4),
            "mean_conf": round(float(self.mean_conf), 4),
            "status": self.status,
        }


class Tracker:
    """Track lifecycle bookkeeping (FR-09, FR-10)."""

    def __init__(self, lost_after_frames: int = 30):
        self.lost_after = int(lost_after_frames)
        self._tracks: dict[int, dict] = {}
        self.max_simultaneous = 0
        self.total_created = 0

    def update(self, detections: list[Detection], frame_no: int) -> list[TrackSummary]:
        """Register this frame's detections; return live track summaries."""
        seen: set[int] = set()
        for det in detections:
            if det.track_id is None:
                continue
            tid = int(det.track_id)
            seen.add(tid)
            rec = self._tracks.get(tid)
            if rec is None:
                rec = {
                    "track_id": tid, "class_id": det.class_id,
                    "class_name": det.class_name, "first_frame": frame_no,
                    "last_frame": frame_no, "frames_seen": 0,
                    "conf_sum": 0.0, "max_conf": 0.0, "status": "active",
                }
                self._tracks[tid] = rec
                self.total_created += 1
            rec["last_frame"] = frame_no
            rec["frames_seen"] += 1
            rec["conf_sum"] += float(det.conf)
            rec["max_conf"] = max(rec["max_conf"], float(det.conf))
            rec["status"] = "active"
        for tid, rec in self._tracks.items():
            if tid not in seen and rec["status"] == "active":
                if frame_no - rec["last_frame"] > self.lost_after:
                    rec["status"] = "lost"
        self.max_simultaneous = max(self.max_simultaneous, len(seen))
        return [self._summary(rec) for rec in self._tracks.values()
                if rec["status"] == "active"]

    @staticmethod
    def _summary(rec: dict) -> TrackSummary:
        return TrackSummary(
            track_id=rec["track_id"], class_id=rec["class_id"],
            class_name=rec["class_name"], first_frame=rec["first_frame"],
            last_frame=rec["last_frame"], frames_seen=rec["frames_seen"],
            max_conf=rec["max_conf"],
            mean_conf=rec["conf_sum"] / max(rec["frames_seen"], 1),
            status=rec["status"],
        )

    def active_summaries(self) -> list[TrackSummary]:
        """Summaries for currently active tracks (read-only)."""
        return [self._summary(rec) for rec in self._tracks.values()
                if rec["status"] == "active"]

    def all_summaries(self, end_status: str = "ended") -> list[TrackSummary]:
        """Summaries for every track seen, with final status applied."""
        out = []
        for rec in self._tracks.values():
            rec = dict(rec)
            if rec["status"] == "active":
                rec["status"] = end_status
            out.append(self._summary(rec))
        return out

    def reset(self) -> None:
        self._tracks.clear()
        self.max_simultaneous = 0
        self.total_created = 0
