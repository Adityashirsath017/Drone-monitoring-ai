"""Session runner: video -> detection -> tracking -> annotation -> storage.

Owns the processing lifecycle for one session (FR-12, FR-14..FR-16):
start / stop / reset, real measured FPS and latency (FR-15), session
metadata and frame/track summaries in MongoDB (FR-16), and the latest
annotated frame for the dashboard MJPEG stream.

Runs the frame loop in a background thread; the dashboard reads state
through thread-safe accessors. Includes the additional requirements
AD-01 threat prioritisation (scoring only), AD-02 software-only
cueing (operator decides), and AD-03 mother-drone identification.
No countermeasure or weapon code exists anywhere in this module.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..cueing.cue import CuePublisher
from ..detection.detector import Detector
from ..input.video_source import SourceError, VideoSource
from ..mother.mother import VideoTrack, score_mother
from ..storage.mongo_store import MongoStore
from ..threat.prioritise import TrackState, rank_tracks
from ..tracking.tracker import Tracker
from ..utils.config import PROJECT_ROOT, get, resolve_path
from ..visualization.annotate import annotate


class RunnerError(RuntimeError):
    """Raised when a session cannot be started or controlled."""


class SessionRunner:
    """One processing session. Create one per application lifetime."""

    def __init__(self, config: dict, store: MongoStore | None = None,
                 store_manager=None):
        self.config = config
        # Either a fixed store (direct injection, used by tests) or a
        # manager that (re)creates the store whenever MongoDB is
        # reachable (BUG-2: recovery without an app restart).
        self._store_manager = store_manager
        self._store = store
        self.detector: Detector | None = None
        self.model_classes: list[str] = []
        self.model_status = "not loaded"
        self.model_error: str | None = None
        self._load_model()

        self.source: VideoSource | None = None
        self.source_meta: dict = {}
        self.session_id: str | None = None
        self._session_source: str | int | None = None
        self._session_started_at: datetime | None = None
        # True once this session has a document in MongoDB. A session
        # started while MongoDB was down is logged retroactively the
        # moment the database returns (see _ensure_session_logged).
        self._session_in_db = False
        self.status = "idle"  # idle | running | stopped | completed | error
        self.error: str | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        # RLock: state() is called from reset()/_finalise() while the lock
        # is already held by the same thread.
        self._lock = threading.RLock()
        self._latest_jpg: bytes | None = None
        self._latest_frame_no = 0

        # Live metrics (measured, never estimated).
        self.frames_processed = 0
        self.detections_total = 0
        self.per_class_counts: Counter = Counter()
        self._latencies: list[float] = []
        self._fps_samples: list[float] = []
        self._session_start = 0.0
        self._tracker = Tracker()
        self._writer: cv2.VideoWriter | None = None
        self.annotated_video_path: str | None = None
        self.show_classes: set[str] | None = None  # FR-07 display filter

        # AD-01..AD-03: threat prioritisation, mother identification, cueing.
        # Scoring only; the engagement decision always stays with the
        # human operator. No countermeasure/weapon code exists.
        defended = get(self.config, "threat", "defended_point", default=[0.5, 0.85])
        self.defended = (float(defended[0]), float(defended[1]))
        self.mother_every = int(get(self.config, "mother", "refresh_frames", default=30))
        self.mother_threshold = float(get(self.config, "mother", "threshold", default=0.55))
        self.mother_id: int | None = None
        self.mother_conf = 0.0
        # Full score_mother() result (per-track scores + threshold +
        # reason), exposed to the dashboard Mother Drone panel. The
        # scoring math/weights/threshold are unchanged (AD-03).
        self.mother_detail: dict | None = None
        self._video_tracks: dict[int, VideoTrack] = {}
        self._prev_pos: dict[int, tuple[float, float]] = {}
        self.ranked_tracks: list[dict] = []
        cue_dir = resolve_path(self.config, "cueing", "out_dir", default="runs/cues")
        self.cue_pub = CuePublisher(cue_dir)
        self.cue_every_s = float(get(self.config, "cueing", "every_s", default=1.0))
        self.cue_max = int(get(self.config, "cueing", "max_cues", default=3))
        self._last_cue_t = 0.0
        self.latest_cues: list[dict] = []

    # ------------------------------------------------------------ store
    @property
    def store(self) -> MongoStore | None:
        """Current MongoStore, resolved fresh on every access so a
        mongod outage and its recovery are picked up without an app
        restart. With a store_manager this goes through it; otherwise
        it is the store passed to __init__."""
        manager = getattr(self, "_store_manager", None)
        if manager is not None:
            return manager.get()
        return self._store

    @store.setter
    def store(self, value: MongoStore | None) -> None:
        self._store = value

    def _ensure_session_logged(self, store: MongoStore | None = None) -> None:
        """Create this session's MongoDB document (once) as soon as a
        store is available. Called at start and on every frame while
        the session is unlogged, so a session started during a mongod
        outage is recorded retroactively when the database returns,
        with its real start time."""
        if self._session_in_db or self.session_id is None:
            return
        store = store if store is not None else self.store
        if store is None:
            return
        try:
            store.create_session({
                "session_id": self.session_id,
                "source": str(self._session_source),
                "source_type": self.source_meta.get("source_type"),
                "model_name": get(self.config, "model", "name", default="yolo11s"),
                "model_path": str(resolve_path(self.config, "model", "weights")),
                "config": {
                    "conf": self.detector.conf,
                    "iou": self.detector.iou,
                    "tracker": self.detector.tracker,
                    "imgsz": self.detector.imgsz,
                    "classes": list(self.detector.classes),
                },
                "started_at": self._session_started_at or datetime.now(timezone.utc),
                "status": "running",
                "annotated_video_path": self.annotated_video_path,
            })
            store.add_event(self.session_id, "session_start",
                            f"started on {self._session_source}")
            self._session_in_db = True
        except Exception as exc:  # noqa: BLE001 - log, keep running
            self.error = f"MongoDB write failed: {exc}"

    # ------------------------------------------------------------ model
    def _load_model(self) -> None:
        weights = resolve_path(self.config, "model", "weights")
        try:
            self.detector = Detector(
                weights,
                conf=get(self.config, "model", "conf", default=0.35),
                iou=get(self.config, "model", "iou", default=0.45),
                tracker=get(self.config, "model", "tracker", default="bytetrack.yaml"),
                imgsz=get(self.config, "model", "imgsz", default=640),
                classes=get(self.config, "model", "classes", default=None),
            )
            self.model_classes = self.detector.load()
            self.model_status = "loaded"
            self.model_error = None
        except Exception as exc:  # noqa: BLE001 - report, do not crash
            self.detector = None
            self.model_status = "error"
            self.model_error = str(exc)

    # ------------------------------------------------------------ control (FR-12)
    def start(self, source: str | int | None = None,
              conf: float | None = None) -> str:
        """Start a new session. Returns the session id.

        Raises RunnerError with an actionable message on failure.
        """
        with self._lock:
            if self.status == "running":
                raise RunnerError("a session is already running; stop it first")
            if self.detector is None:
                raise RunnerError(
                    f"model is not loaded: {self.model_error or 'unknown error'}. "
                    "Fix 'model.weights' in configs/config.yaml and restart."
                )
            if conf is not None:
                self.detector.set_conf(conf)
            src = source if source is not None else get(
                self.config, "video", "source", default="data/raw/demo_eo.mp4")
            vs = VideoSource(src)
            try:
                meta = vs.open()
            except SourceError as exc:
                raise RunnerError(str(exc)) from exc
            self.source = vs
            self.source_meta = meta
            self.session_id = uuid.uuid4().hex[:16]
            self._session_source = src
            self._session_started_at = datetime.now(timezone.utc)
            self._session_in_db = False
            self.status = "running"
            self.error = None
            self.frames_processed = 0
            self.detections_total = 0
            self.per_class_counts = Counter()
            self._latencies = []
            self._fps_samples = []
            self._tracker.reset()
            self._video_tracks = {}
            self._prev_pos = {}
            self.ranked_tracks = []
            self.mother_id = None
            self.mother_conf = 0.0
            self.mother_detail = None
            self.latest_cues = []
            self._last_cue_t = 0.0
            self._session_start = time.perf_counter()
            self._stop.clear()
            runs_dir = PROJECT_ROOT / "runs"
            runs_dir.mkdir(parents=True, exist_ok=True)
            out_path = runs_dir / f"session_{self.session_id}_annotated.mp4"
            self.annotated_video_path = str(out_path)
            fps = meta.get("fps") or 20.0
            w, h = meta.get("width", 640), meta.get("height", 480)
            self._writer = cv2.VideoWriter(
                str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            # Log the session now if MongoDB is up; otherwise the frame
            # loop retries on every frame until it returns.
            self._ensure_session_logged()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return self.session_id

    def stop(self) -> dict:
        """Stop the running session and finalise its records."""
        with self._lock:
            if self.status != "running":
                return self.state()
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        return self._finalise("stopped")

    def reset(self) -> dict:
        """Stop any session and clear state back to idle (FR-12)."""
        if self.status == "running":
            self.stop()
        with self._lock:
            self.session_id = None
            self._session_started_at = None
            self._session_in_db = False
            self.status = "idle"
            self.error = None
            self.frames_processed = 0
            self.detections_total = 0
            self.per_class_counts = Counter()
            self._latencies = []
            self._fps_samples = []
            self._latest_jpg = None
            self._latest_frame_no = 0
            self._tracker.reset()
            self._video_tracks = {}
            self._prev_pos = {}
            self.ranked_tracks = []
            self.mother_id = None
            self.mother_conf = 0.0
            self.mother_detail = None
            self.latest_cues = []
            if self.source is not None:
                self.source.release()
                self.source = None
            self.source_meta = {}
            self.annotated_video_path = None
            return self.state()

    # ------------------------------------------------------------ loop
    def _loop(self) -> None:
        assert self.source is not None and self.detector is not None
        loop_video = bool(get(self.config, "video", "loop", default=True))
        store_frames = bool(get(self.config, "runtime", "store_frame_results", default=True))
        skip_empty = bool(get(self.config, "runtime", "skip_empty_frames", default=False))
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                ok, frame, frame_no, ts_ms = self.source.read()
                if not ok:
                    if loop_video and self.source.kind == "file":
                        self.source.seek_start()
                        continue
                    break
                dets = self.detector.track_frame(frame)
                self._tracker.update(dets, frame_no)
                infer_ms = self.detector.last_infer_ms
                # --- AD-01 threat prioritisation (scoring only) ---
                states: list[TrackState] = []
                fps = self.source_meta.get("fps") or 20.0
                dt = 1.0 / max(fps, 1.0)
                for d in dets:
                    if d.track_id is None:
                        continue
                    px, py = self._prev_pos.get(d.track_id, (d.xc, d.yc))
                    vx = (d.xc - px) / dt
                    vy = (d.yc - py) / dt
                    self._prev_pos[d.track_id] = (d.xc, d.yc)
                    states.append(TrackState(
                        track_id=d.track_id, cls=d.class_id,
                        x=d.xc, y=d.yc, w=d.w, h=d.h,
                        vx=vx, vy=vy, speed=float(np.hypot(vx, vy)),
                        conf=d.conf, age_frames=frame_no))
                    if d.class_id == 0:
                        vt = self._video_tracks.setdefault(
                            d.track_id, VideoTrack(d.track_id))
                        vt.add(d.xc, d.yc, d.w, d.h, d.conf, vx, vy,
                               frame_no=frame_no)
                self.ranked_tracks = rank_tracks(states, self.defended)
                # --- AD-03 mother-drone identification (behaviour scoring) ---
                if frame_no % self.mother_every == 0:
                    res = score_mother(list(self._video_tracks.values()),
                                       threshold=self.mother_threshold)
                    self.mother_id = res["mother_id"]
                    self.mother_conf = res["confidence"]
                    self.mother_detail = {
                        "threshold": self.mother_threshold,
                        "mother_id": res.get("mother_id"),
                        "confidence": res.get("confidence", 0.0),
                        "reason": res.get("reason"),
                        "scores": res.get("scores", {}),
                    }
                # --- AD-02 software-only cueing (operator decides) ---
                now = time.time()
                if self.ranked_tracks and now - self._last_cue_t >= self.cue_every_s:
                    self.latest_cues = self.cue_pub.publish(
                        self.ranked_tracks, self.mother_id, max_cues=self.cue_max)
                    self._last_cue_t = now
                threat_by_id = {t["track_id"]: t for t in self.ranked_tracks}
                annotated = annotate(frame, dets, frame_no, infer_ms,
                                     show_classes=self.show_classes,
                                     ranked=self.ranked_tracks,
                                     mother_id=self.mother_id,
                                     defended=self.defended)
                if self._writer is not None:
                    self._writer.write(annotated)
                _, jpg = cv2.imencode(
                    ".jpg", annotated,
                    [cv2.IMWRITE_JPEG_QUALITY,
                     int(get(self.config, "runtime", "jpeg_quality", default=80))])
                with self._lock:
                    self._latest_jpg = jpg.tobytes()
                    self._latest_frame_no = frame_no
                    self.frames_processed += 1
                    self.detections_total += len(dets)
                    for d in dets:
                        self.per_class_counts[d.class_name] += 1
                    self._latencies.append(infer_ms)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    if wall_ms > 0:
                        self._fps_samples.append(1000.0 / wall_ms)
                store = self.store
                if store is not None and store_frames:
                    # A session started during an outage is logged
                    # retroactively the moment MongoDB returns.
                    self._ensure_session_logged(store)
                    if dets or not skip_empty:
                        try:
                            det_dicts = []
                            for d in dets:
                                dd = d.as_dict()
                                t = threat_by_id.get(d.track_id) if d.track_id is not None else None
                                if t:
                                    dd["threat"] = t["threat"]
                                    dd["rank"] = t["rank"]
                                    dd["is_drone"] = t["is_drone"]
                                    dd["time_to_reach_s"] = t["time_to_reach_s"]
                                if self.mother_id is not None and d.track_id == self.mother_id:
                                    dd["mother"] = True
                                det_dicts.append(dd)
                            store.add_frame_results(
                                self.session_id, frame_no, ts_ms, infer_ms, det_dicts)
                            for d in dets:
                                if d.track_id is not None:
                                    store.upsert_track(
                                        self.session_id, d.track_id,
                                        d.class_id, d.class_name,
                                        frame_no, d.conf)
                        except Exception:  # noqa: BLE001 - never kill the loop
                            pass
        except Exception as exc:  # noqa: BLE001 - surface in state
            with self._lock:
                self.error = f"processing failed: {exc}"
                self.status = "error"
            if self._session_in_db and self.session_id:
                try:
                    self.store.add_event(self.session_id, "error", str(exc))
                except Exception:  # noqa: BLE001
                    pass
            return
        finally:
            if self._writer is not None:
                self._writer.release()
                self._writer = None
        if not self._stop.is_set():
            self._finalise("completed")

    # ------------------------------------------------------------ finalise
    def _finalise(self, status: str) -> dict:
        with self._lock:
            self.status = status
            if self.source is not None:
                self.source.release()
                self.source = None
            summary = self._summary_dict()
            # If MongoDB returned only now, log the session first so the
            # finish below has a document to update.
            self._ensure_session_logged()
            if self._session_in_db and self.session_id:
                store = self.store
                if store is not None:
                    try:
                        # Track documents were accumulated per frame in _loop.
                        store.finish_session(self.session_id, summary, status=status)
                        store.add_event(self.session_id, "session_stop",
                                        f"session {status}: {summary['frames_processed']} frames")
                    except Exception as exc:  # noqa: BLE001
                        self.error = f"MongoDB write failed: {exc}"
            return self.state()

    def _summary_dict(self) -> dict:
        lat = np.array(self._latencies) if self._latencies else np.array([0.0])
        fps = np.array(self._fps_samples) if self._fps_samples else np.array([0.0])
        return {
            "frames_processed": self.frames_processed,
            "duration_s": round(time.perf_counter() - self._session_start, 2)
            if self._session_start else 0.0,
            "fps_mean": round(float(np.mean(fps)), 2),
            "latency_ms_mean": round(float(np.mean(lat)), 2),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
            "max_simultaneous_tracks": self._tracker.max_simultaneous,
            "tracks_created": self._tracker.total_created,
            "detections_total": self.detections_total,
            "per_class_counts": dict(self.per_class_counts),
            "mother_id": self.mother_id,
            "mother_conf": self.mother_conf,
        }

    # ------------------------------------------------------------ state (FR-14/15)
    def state(self) -> dict:
        with self._lock:
            summary = self._summary_dict()
            return {
                "session_id": self.session_id,
                "status": self.status,
                "error": self.error,
                "source": self.source_meta,
                "model": {
                    "status": self.model_status,
                    "error": self.model_error,
                    "classes": list(self.model_classes),
                    "conf": self.detector.conf if self.detector else None,
                    "weights": str(resolve_path(self.config, "model", "weights"))
                    if self.detector else None,
                },
                "frame": self._latest_frame_no,
                "frames_processed": self.frames_processed,
                "tracks": [t.as_dict() for t in self._tracker.active_summaries()],
                "ranked_tracks": self.ranked_tracks,
                "mother_id": self.mother_id,
                "mother_conf": self.mother_conf,
                "mother_detail": self.mother_detail,
                "cues": self.latest_cues,
                "metrics": summary,
                "annotated_video": self.annotated_video_path,
            }

    def latest_jpg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpg
