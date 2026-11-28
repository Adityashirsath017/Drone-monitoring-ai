"""Operator dashboard (FR-12..FR-15, FR-19, FR-26, FR-27).

Flask backend, plain HTML/CSS/JS frontend (no build tools).

Routes:
  /                          dashboard page
  /video_feed                MJPEG stream of the annotated pipeline output
  /api/state                 live session state + metrics + active tracks
  /api/control               POST {action: start|stop|reset, source?, conf?}
  /api/display               POST {classes: [...]} class display filter (FR-07)
  /api/health                runtime diagnostics (FR-26)
  /api/sessions              past sessions from MongoDB (FR-16/FR-27)
  /api/session/<id>          session detail + tracks
  /api/session/<id>/export   ?format=json|csv  (FR-19)
  /api/evaluations           evaluation reports from MongoDB (FR-18)
  /api/evaluation/<id>       one evaluation report
  /runs/<file>               annotated video file for session playback (FR-27)

Binds to localhost by default (NFR-09). All results are labelled as
AI predictions (NFR-07). Threat ranking (AD-01), software-only cueing
(AD-02) and mother-drone flagging (AD-03) are scoring and messaging
only: every cue carries engagement HUMAN_DECISION_REQUIRED and the
engagement decision stays with the human operator. No jamming,
blocking, spoofing, takeover or weapon control exists here.
"""
from __future__ import annotations

import io
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file, send_from_directory

from ..pipeline.runner import RunnerError, SessionRunner
from ..storage.export import (
    export_evaluation_csv,
    export_evaluation_json,
    export_session_csv,
    export_session_json,
)
from ..storage.mongo_store import MongoStoreManager
from ..utils.config import PROJECT_ROOT, get, load_config, resolve_path
from ..utils.health import health_snapshot

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(config: dict | None = None) -> Flask:
    config = config or load_config()
    mongo_cfg = config.get("mongo", {})
    # The manager owns one MongoClient and (re)creates the store
    # whenever MongoDB is reachable, so the app recovers from a mongod
    # outage without a restart (BUG-2). When MongoDB is down,
    # manager.get() returns None and storage endpoints answer 503.
    manager = MongoStoreManager(
        uri=mongo_cfg.get("uri", "mongodb://127.0.0.1:27017"),
        db_name=mongo_cfg.get("db", "drone_monitoring"))

    runner = SessionRunner(config, store_manager=manager)
    app = Flask(__name__, template_folder=str(TEMPLATE_DIR),
                static_folder=str(STATIC_DIR))
    app.config["runner"] = runner
    app.config["store_manager"] = manager
    # Startup snapshot for backwards compatibility; live access must go
    # through the manager (it may be None now and live later).
    app.config["store"] = manager.get()
    app.config["app_config"] = config

    # ------------------------------------------------------------------ pages
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/video_feed")
    def video_feed():
        def gen():
            while True:
                jpg = runner.latest_jpg()
                if jpg is None:
                    time.sleep(0.1)
                    continue
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.05)
        return Response(gen(),
                        mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/runs/<path:filename>")
    def runs_file(filename: str):
        runs_dir = PROJECT_ROOT / "runs"
        target = (runs_dir / filename).resolve()
        if not str(target).startswith(str(runs_dir.resolve())):
            return jsonify({"error": "invalid file path"}), 400
        if not target.exists():
            return jsonify({"error": f"file not found: {filename}"}), 404
        return send_from_directory(str(runs_dir), filename)

    # ------------------------------------------------------------------ state
    @app.route("/api/state")
    def api_state():
        state = runner.state()
        store = manager.get()
        state["mongodb"] = {
            "reachable": store is not None,
            "error": None if store is not None else manager.error,
        }
        return jsonify(state)

    @app.route("/api/health")
    def api_health():
        snap = health_snapshot(
            mongo_ping=manager.ping,
            model_status=runner.model_status,
            model_error=runner.model_error,
            weights_path=resolve_path(config, "model", "weights"),
        )
        return jsonify(snap)

    # ---------------------------------------------------------------- control
    @app.route("/api/control", methods=["POST"])
    def api_control():
        body = request.get_json(silent=True) or {}
        action = str(body.get("action", "")).lower()
        try:
            if action == "start":
                source = body.get("source") or None
                conf = body.get("conf")
                sid = runner.start(source=source,
                                   conf=float(conf) if conf is not None else None)
                return jsonify({"ok": True, "session_id": sid, **runner.state()})
            if action == "stop":
                return jsonify({"ok": True, **runner.stop()})
            if action == "reset":
                return jsonify({"ok": True, **runner.reset()})
            return jsonify({"ok": False,
                            "error": f"unknown action '{action}'; use start, stop or reset"}), 400
        except RunnerError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except (ValueError, TypeError) as exc:
            return jsonify({"ok": False, "error": f"invalid request: {exc}"}), 400

    @app.route("/api/display", methods=["POST"])
    def api_display():
        body = request.get_json(silent=True) or {}
        classes = body.get("classes")
        if classes is None:
            runner.show_classes = None
        else:
            valid = set(runner.model_classes)
            chosen = [c for c in classes if c in valid]
            runner.show_classes = set(chosen) if chosen else set()
        return jsonify({"ok": True,
                        "show_classes": sorted(runner.show_classes)
                        if runner.show_classes is not None else None})

    # ------------------------------------------------------- sessions / export
    @app.route("/cue/latest")
    def cue_latest():
        # Only cues from the current live session (in-memory). A cue
        # file left by an earlier run is stale by definition and must
        # never be presented as the latest cue (BUG-3).
        return jsonify(runner.latest_cues)

    @app.route("/cue/history")
    def cue_history():
        return jsonify(runner.cue_pub.latest())

    @app.route("/api/sessions")
    def api_sessions():
        store = manager.get()
        if store is None:
            return jsonify({"ok": False, "error": "MongoDB is not connected",
                            "sessions": []}), 503
        return jsonify({"ok": True, "sessions": store.list_sessions(limit=20)})

    @app.route("/api/session/<session_id>")
    def api_session(session_id: str):
        store = manager.get()
        if store is None:
            return jsonify({"ok": False, "error": "MongoDB is not connected"}), 503
        sess = store.get_session(session_id)
        if sess is None:
            return jsonify({"ok": False, "error": "session not found"}), 404
        return jsonify({"ok": True, "session": sess,
                        "tracks": store.get_tracks(session_id),
                        "frame_results_count": len(store.get_frame_results(session_id))})

    @app.route("/api/session/<session_id>/export")
    def api_session_export(session_id: str):
        store = manager.get()
        if store is None:
            return jsonify({"ok": False, "error": "MongoDB is not connected"}), 503
        fmt = str(request.args.get("format", "json")).lower()
        out_dir = PROJECT_ROOT / "runs" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            if fmt == "json":
                path = export_session_json(store, session_id,
                                           str(out_dir / f"session_{session_id}.json"))
                return send_file(path, as_attachment=True,
                                 download_name=Path(path).name)
            if fmt == "csv":
                f_csv, t_csv = export_session_csv(store, session_id, str(out_dir))
                # Return the frame-results CSV; the tracks CSV sits next to it.
                return send_file(f_csv, as_attachment=True,
                                 download_name=Path(f_csv).name)
            return jsonify({"ok": False,
                            "error": "format must be json or csv"}), 400
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404

    @app.route("/api/evaluations")
    def api_evaluations():
        store = manager.get()
        if store is None:
            return jsonify({"ok": False, "error": "MongoDB is not connected",
                            "evaluations": []}), 503
        return jsonify({"ok": True, "evaluations": store.list_evaluations(limit=20)})

    @app.route("/api/evaluation/<eval_id>")
    def api_evaluation(eval_id: str):
        store = manager.get()
        if store is None:
            return jsonify({"ok": False, "error": "MongoDB is not connected"}), 503
        rep = store.get_evaluation(eval_id)
        if rep is None:
            return jsonify({"ok": False, "error": "evaluation not found"}), 404
        return jsonify({"ok": True, "evaluation": rep})

    @app.route("/api/evaluation/<eval_id>/export")
    def api_evaluation_export(eval_id: str):
        store = manager.get()
        if store is None:
            return jsonify({"ok": False, "error": "MongoDB is not connected"}), 503
        fmt = str(request.args.get("format", "json")).lower()
        out_dir = PROJECT_ROOT / "runs" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            if fmt == "json":
                path = export_evaluation_json(store, eval_id,
                                              str(out_dir / f"evaluation_{eval_id}.json"))
            elif fmt == "csv":
                path = export_evaluation_csv(store, eval_id,
                                             str(out_dir / f"evaluation_{eval_id}.csv"))
            else:
                return jsonify({"ok": False,
                                "error": "format must be json or csv"}), 400
            return send_file(path, as_attachment=True, download_name=Path(path).name)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404

    return app


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Drone Monitoring AI - operator dashboard")
    ap.add_argument("--config", default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    config = load_config(args.config)
    host = args.host or get(config, "dashboard", "host", default="127.0.0.1")
    port = args.port or int(get(config, "dashboard", "port", default=5000))
    app = create_app(config)
    print(f"dashboard at http://{host}:{port}/  (localhost only by default)")
    app.run(host=host, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
