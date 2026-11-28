"""MongoDB storage layer for the AI-Based Drone Observation & Monitoring System.

Collections (database ``drone_monitoring`` by default):
- sessions: one document per processing run.
- frame_results: per-frame detections for a session.
- tracks: accumulated per-track statistics for a session.
- events: timestamped log events for a session.
- evaluations: offline evaluation reports.

Detection dicts and session summaries are stored exactly as given
(extra keys such as ``threat``, ``rank``, ``is_drone``,
``time_to_reach_s``, ``mother`` on detections, or ``mother_id`` /
``mother_conf`` on summaries pass through untouched).

All datetimes are stored as real datetimes. Returned dicts are plain
JSON-serialisable dicts (``_id`` converted to ``str`` when present).
No threat scoring, mother-drone, cueing, or countermeasure logic lives
here: this module only persists what the pipeline hands it.
"""

from __future__ import annotations

import threading
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from pymongo import ASCENDING, MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _plain(doc: dict | None) -> dict | None:
    """Return a JSON-serialisable copy of a Mongo document."""
    if doc is None:
        return None
    out = deepcopy(doc)
    if "_id" in out:
        out["_id"] = str(out["_id"])
    return out


class MongoStore:
    """Thin persistence layer over a local MongoDB database."""

    def __init__(
        self,
        uri: str = "mongodb://127.0.0.1:27017",
        db_name: str = "drone_monitoring",
        timeout_ms: int = 2000,
        client: MongoClient | None = None,
    ) -> None:
        """Create the store.

        With ``client`` given (a MongoStoreManager sharing one client),
        that client is used and is NOT closed by this store; otherwise
        a new client is created and owned here. Either way the
        constructor fails fast with a clear error naming the URI when
        MongoDB does not answer.
        """
        self.uri = uri
        self.db_name = db_name
        self._owns_client = client is None
        try:
            if client is not None:
                self.client = client
            else:
                self.client = MongoClient(uri, serverSelectionTimeoutMS=timeout_ms)
            # Fail fast with a clear error naming the URI.
            self.client.admin.command("ping")
        except (ConnectionFailure, ServerSelectionTimeoutError) as exc:
            raise ConnectionError(
                f"Could not connect to MongoDB at {uri}: {exc}"
            ) from exc
        self.db = self.client[db_name]
        self.sessions = self.db["sessions"]
        self.frame_results = self.db["frame_results"]
        self.tracks = self.db["tracks"]
        self.events = self.db["events"]
        self.evaluations = self.db["evaluations"]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self.sessions.create_index("session_id", unique=True)
        self.frame_results.create_index(
            [("session_id", ASCENDING), ("frame_no", ASCENDING)]
        )
        self.tracks.create_index(
            [("session_id", ASCENDING), ("track_id", ASCENDING)], unique=True
        )
        self.events.create_index([("session_id", ASCENDING), ("at", ASCENDING)])
        self.evaluations.create_index("eval_id", unique=True)

    # -- health ---------------------------------------------------------
    def ping(self) -> bool:
        try:
            self.client.admin.command("ping")
            return True
        except (ConnectionFailure, ServerSelectionTimeoutError):
            return False

    # -- sessions -------------------------------------------------------
    def create_session(self, meta: dict) -> str:
        session_id = meta.get("session_id") or uuid.uuid4().hex
        doc: dict[str, Any] = {
            "session_id": session_id,
            "source": meta.get("source"),
            "source_type": meta.get("source_type"),
            "model_name": meta.get("model_name"),
            "model_path": meta.get("model_path"),
            "config": meta.get("config") or {},
            "started_at": meta.get("started_at") or _utcnow(),
            "ended_at": meta.get("ended_at"),
            "status": meta.get("status", "running"),
            "frames_processed": meta.get("frames_processed", 0),
            "duration_s": meta.get("duration_s"),
            "summary": meta.get("summary") or {},
            "annotated_video_path": meta.get("annotated_video_path"),
        }
        self.sessions.insert_one(doc)
        return session_id

    def get_session(self, session_id: str) -> dict | None:
        return _plain(self.sessions.find_one({"session_id": session_id}))

    def list_sessions(self, limit: int = 20) -> list[dict]:
        cursor = (
            self.sessions.find().sort("started_at", -1).limit(limit)
        )
        return [_plain(d) for d in cursor]

    def finish_session(
        self, session_id: str, summary: dict, status: str = "completed"
    ) -> None:
        result = self.sessions.update_one(
            {"session_id": session_id},
            {
                "$set": {
                    "summary": summary,
                    "status": status,
                    "ended_at": _utcnow(),
                }
            },
        )
        if result.matched_count == 0:
            raise ValueError(f"Session not found: {session_id}")

    # -- frame results --------------------------------------------------
    def add_frame_results(
        self,
        session_id: str,
        frame_no: int,
        timestamp_ms: float,
        latency_ms: float,
        detections: list[dict],
    ) -> None:
        doc: dict[str, Any] = {
            "session_id": session_id,
            "frame_no": int(frame_no),
            "timestamp_ms": timestamp_ms,
            "latency_ms": latency_ms,
            "detections": deepcopy(detections),
        }
        self.frame_results.insert_one(doc)
        self.sessions.update_one(
            {"session_id": session_id}, {"$inc": {"frames_processed": 1}}
        )

    def get_frame_results(
        self, session_id: str, limit: int | None = None
    ) -> list[dict]:
        cursor = self.frame_results.find({"session_id": session_id}).sort(
            "frame_no", ASCENDING
        )
        if limit is not None:
            cursor = cursor.limit(limit)
        return [_plain(d) for d in cursor]

    # -- tracks ---------------------------------------------------------
    def upsert_track(
        self,
        session_id: str,
        track_id: int,
        class_id: int,
        class_name: str,
        frame_no: int,
        conf: float,
    ) -> None:
        frame_no = int(frame_no)
        self.tracks.update_one(
            {"session_id": session_id, "track_id": track_id},
            {
                # NOTE: each path may appear in only ONE update operator
                # per update, so $setOnInsert holds insert-only fields,
                # $set holds always-set fields, $inc the counters, and
                # $max the running maximum. mean_conf is set by the
                # follow-up update below (needs the post-inc totals).
                "$setOnInsert": {
                    "session_id": session_id,
                    "track_id": track_id,
                    "first_frame": frame_no,
                },
                "$set": {"last_frame": frame_no, "class": class_name,
                         "class_id": class_id},
                "$inc": {"frames_seen": 1, "_conf_sum": conf},
                "$max": {"max_conf": conf},
            },
            upsert=True,
        )
        # mean_conf = running confidence sum / frames seen.
        doc = self.tracks.find_one(
            {"session_id": session_id, "track_id": track_id}
        )
        if doc is not None and doc.get("frames_seen"):
            self.tracks.update_one(
                {"session_id": session_id, "track_id": track_id},
                {"$set": {"mean_conf": doc["_conf_sum"] / doc["frames_seen"]}},
            )

    def get_tracks(self, session_id: str) -> list[dict]:
        cursor = self.tracks.find({"session_id": session_id}).sort(
            "track_id", ASCENDING
        )
        docs = []
        for d in cursor:
            d = _plain(d)
            d.pop("_conf_sum", None)
            docs.append(d)
        return docs

    # -- events ---------------------------------------------------------
    def add_event(self, session_id: str, type: str, message: str) -> None:
        self.events.insert_one(
            {
                "session_id": session_id,
                "type": type,
                "message": message,
                "at": _utcnow(),
            }
        )

    # -- evaluations ----------------------------------------------------
    def save_evaluation(self, report: dict) -> str:
        eval_id = report.get("eval_id") or uuid.uuid4().hex
        doc = deepcopy(report)
        doc["eval_id"] = eval_id
        doc.setdefault("created_at", _utcnow())
        self.evaluations.insert_one(doc)
        return eval_id

    def get_evaluation(self, eval_id: str) -> dict | None:
        return _plain(self.evaluations.find_one({"eval_id": eval_id}))

    def list_evaluations(self, limit: int = 20) -> list[dict]:
        cursor = (
            self.evaluations.find().sort("created_at", -1).limit(limit)
        )
        return [_plain(d) for d in cursor]

    # -- lifecycle ------------------------------------------------------
    def close(self) -> None:
        # Only close a client this store owns. A store built around a
        # manager-shared client must not close it: the manager keeps it
        # alive so a later reconnect can reuse it.
        if self._owns_client:
            self.client.close()


class MongoStoreManager:
    """Owns one MongoClient and (re)creates the MongoStore around it.

    The store is created lazily and rebuilt whenever MongoDB becomes
    reachable again, so the dashboard recovers from a mongod outage
    without an app restart (BUG-2). When MongoDB is down, get()
    returns None and callers degrade gracefully (503 on storage
    endpoints, dashboard still serves).

    One client is shared for the manager's lifetime: it is created
    once, never discarded on failure, and pymongo's own background
    monitor keeps tracking the server, so no client (and no monitor
    thread) is leaked by repeated retries while MongoDB is down.
    The probe timeout is short (default 300 ms) so a status check
    never blocks the dashboard for long while MongoDB is down.
    """

    def __init__(
        self,
        uri: str = "mongodb://127.0.0.1:27017",
        db_name: str = "drone_monitoring",
        probe_timeout_ms: int = 300,
    ) -> None:
        self.uri = uri
        self.db_name = db_name
        self._probe_timeout_ms = probe_timeout_ms
        self._client = MongoClient(uri, serverSelectionTimeoutMS=probe_timeout_ms)
        self._store: MongoStore | None = None
        self._error: str | None = None
        self._lock = threading.Lock()

    def get(self) -> MongoStore | None:
        """Return a live MongoStore, creating (or recreating) it when
        MongoDB is reachable; None when MongoDB is down."""
        with self._lock:
            if self._store is not None:
                try:
                    alive = self._store.ping()
                except Exception:  # noqa: BLE001 - treat as stale
                    alive = False
                if alive:
                    return self._store
                # The server went away mid-session: drop the stale store
                # (do NOT close it: it wraps the shared client).
                self._store = None
            try:
                self._client.admin.command("ping")
            except (ConnectionFailure, ServerSelectionTimeoutError) as exc:
                self._error = (
                    f"Could not connect to MongoDB at {self.uri}: {exc}"
                )
                return None
            try:
                self._store = MongoStore(
                    self.uri, self.db_name, client=self._client
                )
            except Exception as exc:  # noqa: BLE001 - report, keep serving
                self._error = str(exc)
                return None
            self._error = None
            return self._store

    def ping(self) -> bool:
        """True when MongoDB answers right now (reconnects if it can)."""
        return self.get() is not None

    @property
    def error(self) -> str | None:
        """Last connection error, or None when the store is live."""
        return self._error

    def close(self) -> None:
        with self._lock:
            self._store = None
            self._client.close()
