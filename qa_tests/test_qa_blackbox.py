"""Independent black-box QA tests for drone-monitoring-ai.

Written by an independent QA tester, NOT the developer. These tests
exercise the public Flask API, the real YOLOv11s model, the real demo
videos and the real MongoDB — no mocks, no dummy data, no fake metrics.

Run:  .venv/bin/python -m pytest qa_tests/ -v
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from pymongo import MongoClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.app import create_app  # noqa: E402
from src.detection.detector import Detector  # noqa: E402
from src.utils.config import load_config  # noqa: E402

MONGO_URI = "mongodb://127.0.0.1:27017"
MONGO_DB = "drone_monitoring"
DEMO_DRONES = "data/raw/demo_eo_drones.mp4"  # drones visible from frame 0
WEIGHTS = "models/yolo11s_swarm_v4_best.pt"  # swapped to v4 28 Nov 2026


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def qa_client():
    """One Flask app (real model load) shared by all QA tests."""
    config = load_config()
    app = create_app(config)
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


@pytest.fixture(scope="module")
def live_session(qa_client):
    """Start a real live session, wait until >=10 frames are processed,
    yield the session info while it is still running, then stop it."""
    r = qa_client.post("/api/control",
                       json={"action": "start", "source": DEMO_DRONES})
    assert r.status_code == 200, f"start failed: {r.status_code} {r.data[:300]}"
    sid = r.get_json()["session_id"]
    deadline = time.time() + 180
    frames = 0
    while time.time() < deadline:
        st = qa_client.get("/api/state").get_json()
        frames = st.get("frames_processed", 0)
        if frames >= 10:
            break
        time.sleep(2)
    info = {"session_id": sid, "frames_at_yield": frames,
            "state": qa_client.get("/api/state").get_json()}
    yield info
    # Teardown: stop (idempotent) and reset so later tests see a clean app.
    qa_client.post("/api/control", json={"action": "stop"})
    qa_client.post("/api/control", json={"action": "reset"})


@pytest.fixture(scope="module")
def mongo():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    db = client[MONGO_DB]
    yield db
    client.close()


def _iou(a, b) -> float:
    """Independent IoU for normalised centre boxes (own code, not src)."""
    ax1, ay1 = a["xc"] - a["w"] / 2, a["yc"] - a["h"] / 2
    ax2, ay2 = a["xc"] + a["w"] / 2, a["yc"] + a["h"] / 2
    bx1, by1 = b["x"] - b["w"] / 2, b["y"] - b["h"] / 2
    bx2, by2 = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


# ------------------------------------------------------------ QA-01..QA-03
def test_qa01_dashboard_index(qa_client):
    r = qa_client.get("/")
    assert r.status_code == 200, f"GET / -> {r.status_code}"
    html = r.data.decode("utf-8", "replace")
    assert "<html" in html.lower()
    assert "video_feed" in html or "Live" in html
    assert "AI prediction" in html, "dashboard must label results as AI predictions"


def test_qa02_health(qa_client):
    r = qa_client.get("/api/health")
    assert r.status_code == 200
    h = r.get_json()
    assert h["model"]["status"] == "loaded", f"model not loaded: {h['model']}"
    assert h["mongodb"]["reachable"] is True
    assert "cpu_percent" in h or "cpu" in h
    assert "memory" in h or "disk" in h
    assert "python" in h or "torch" in h


def test_qa03_state_idle(qa_client):
    r = qa_client.get("/api/state")
    assert r.status_code == 200
    st = r.get_json()
    assert st["status"] == "idle"
    assert st["model"]["status"] == "loaded"
    assert set(st["model"]["classes"]) == {"drone", "bird", "clutter"}
    assert st["mongodb"]["reachable"] is True


# ------------------------------------------------------------ QA-04..QA-06
def test_qa03b_cue_latest_stale_fallback(qa_client):
    """With NO live session running, /cue/latest must return an empty
    list — never a cue left by an earlier run (BUG-3).

    NOTE (test correction, 28 Nov 2026): the original version of this
    test could never pass with a correct app fix. When
    runs/cues/latest.json existed on disk it asserted the returned
    list was non-empty and then deliberately failed on the cue's age,
    so it failed both when the stale cue was served AND when the
    endpoint correctly returned []. Its only pass path (file absent)
    is outside this app instance's control — any other running
    instance recreates the file. The test now asserts the specified
    behaviour directly: no live session -> empty list, regardless of
    leftover files on disk."""
    r = qa_client.get("/cue/latest")
    assert r.status_code == 200
    cues = r.get_json()
    assert cues == [], (
        f"no live session, but /cue/latest returned a (stale) cue: {cues!r}")


def test_qa04_start_missing_video(qa_client):
    r = qa_client.post("/api/control",
                       json={"action": "start",
                             "source": "data/raw/does_not_exist.mp4"})
    assert r.status_code == 400, f"expected 400, got {r.status_code}: {r.data[:200]}"
    body = r.get_json()
    assert body["ok"] is False
    assert "not found" in body["error"].lower() or "no such" in body["error"].lower()
    assert "Traceback" not in r.data.decode("utf-8", "replace")
    # App must still be idle afterwards (no crash, no stuck state).
    assert qa_client.get("/api/state").get_json()["status"] == "idle"


def test_qa05_unknown_action(qa_client):
    r = qa_client.post("/api/control", json={"action": "explode"})
    assert r.status_code == 400
    body = r.get_json()
    assert body["ok"] is False
    assert "unknown action" in body["error"]
    assert "Traceback" not in r.data.decode("utf-8", "replace")


def test_qa06_bad_model_config():
    """App with a nonexistent weights path must report model error and
    refuse to start with a clear 400 (not a 500/traceback)."""
    config = load_config()
    config["model"] = dict(config["model"])
    config["model"]["weights"] = "models/no_such_weights_qa.pt"
    app = create_app(config)
    app.config["TESTING"] = True
    with app.test_client() as client:
        h = client.get("/api/health").get_json()
        assert h["model"]["status"] == "error", f"expected model error, got {h['model']}"
        assert h["model"]["error"]
        r = client.post("/api/control",
                        json={"action": "start", "source": DEMO_DRONES})
        assert r.status_code == 400
        assert "model is not loaded" in r.get_json()["error"]
        assert "Traceback" not in r.data.decode("utf-8", "replace")


# ------------------------------------------------------------ QA-07..QA-09
def test_qa07_live_session_running(qa_client, live_session):
    st = live_session["state"]
    assert st["status"] == "running", f"status={st['status']} err={st.get('error')}"
    assert live_session["frames_at_yield"] >= 10, (
        f"only {live_session['frames_at_yield']} frames in 180s")
    assert st["metrics"]["detections_total"] > 0, "no detections on a video with drones"
    assert st["metrics"]["latency_ms_mean"] > 0
    assert st["metrics"]["fps_mean"] > 0
    assert st["metrics"]["frames_processed"] >= 10
    per_class = st["metrics"]["per_class_counts"]
    assert per_class.get("drone", 0) > 0, f"no drone detections: {per_class}"
    assert st["annotated_video"] is not None
    assert st["source"]["width"] == 1280 and st["source"]["height"] == 720


def test_qa08_video_feed_mjpeg(qa_client, live_session):
    """MJPEG stream must yield real JPEG frames while session runs."""
    resp = qa_client.get("/video_feed", buffered=False)
    assert resp.status_code == 200
    assert "multipart/x-mixed-replace" in resp.content_type
    try:
        chunk = next(resp.response)
    finally:
        resp.close()
    assert chunk.startswith(b"--frame"), f"bad boundary: {chunk[:60]!r}"
    assert b"Content-Type: image/jpeg" in chunk
    assert b"\xff\xd8\xff" in chunk, "no JPEG magic bytes in MJPEG chunk"


def test_qa09_cues_live(qa_client, live_session):
    """Cues must exist for a live drone session and must be human-decision."""
    deadline = time.time() + 30
    cues = []
    while time.time() < deadline:
        cues = qa_client.get("/cue/latest").get_json()
        if cues:
            break
        time.sleep(2)
    assert isinstance(cues, list) and len(cues) >= 1, "no cue produced in 30s of live drones"
    cue = cues[0]
    assert cue["engagement"] == "HUMAN_DECISION_REQUIRED"
    assert cue["action"].startswith("NONE")
    assert cue["target_class"] == "drone"
    assert cue["priority"] >= 1
    hist = qa_client.get("/cue/history").get_json()
    assert isinstance(hist, list) and len(hist) >= 1
    for c in hist:
        assert c["engagement"] == "HUMAN_DECISION_REQUIRED"


def test_qa10_stop_and_annotated_video(qa_client, live_session):
    sid = live_session["session_id"]
    r = qa_client.post("/api/control", json={"action": "stop"})
    assert r.status_code == 200
    st = r.get_json()
    assert st["status"] == "stopped", f"status={st['status']}"
    frames = st["frames_processed"]
    assert frames >= 10
    ann_path = Path(st["annotated_video"])
    assert ann_path.exists(), f"annotated video missing: {ann_path}"
    assert ann_path.stat().st_size > 10_000, f"annotated video too small: {ann_path.stat().st_size}"
    cap = cv2.VideoCapture(str(ann_path))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    assert (w, h) == (1280, 720), f"annotated dims {(w, h)}"
    assert abs(n - frames) <= 1, f"annotated frames {n} != processed {frames}"
    # Boxes must actually be drawn: annotated frame must differ from the
    # raw frame at the same index (same video, frame 0).
    raw = cv2.VideoCapture(str(PROJECT_ROOT / DEMO_DRONES))
    raw_ok, raw_frame = raw.read()
    raw.release()
    assert raw_ok
    diff = float(np.mean(np.abs(frame.astype(np.int16) - raw_frame.astype(np.int16))))
    assert diff > 0.5, f"annotated frame looks identical to raw (mean diff {diff})"


# ------------------------------------------------------------ QA-11..QA-13
def test_qa11_mongo_direct_after_session(mongo, live_session):
    """Direct pymongo checks — independent of the app's own store code."""
    sid = live_session["session_id"]
    sess = mongo.sessions.find_one({"session_id": sid})
    assert sess is not None, f"no session doc for {sid}"
    assert sess["status"] in ("stopped", "running", "completed")
    assert sess["source"] == DEMO_DRONES
    assert sess.get("model_name")
    assert sess.get("frames_processed", 0) >= 10
    summary = sess.get("summary") or {}
    assert isinstance(summary.get("per_class_counts"), dict)
    fr_count = mongo.frame_results.count_documents({"session_id": sid})
    assert fr_count >= 10, f"only {fr_count} frame_results docs"
    one = mongo.frame_results.find_one({"session_id": sid, "detections.0": {"$exists": True}})
    assert one is not None, "no frame_results doc carries detections"
    det = one["detections"][0]
    for key in ("class", "class_id", "conf", "track_id", "xc", "yc", "w", "h"):
        assert key in det, f"detection missing field {key}"
    tracks = list(mongo.tracks.find({"session_id": sid}))
    assert len(tracks) >= 1
    assert all(t.get("frames_seen", 0) >= 1 for t in tracks)
    events = [e["type"] for e in mongo.events.find({"session_id": sid})]
    assert "session_start" in events
    assert "session_stop" in events


def test_qa12_export_matches_mongo(qa_client, mongo, live_session):
    sid = live_session["session_id"]
    r = qa_client.get(f"/api/session/{sid}/export?format=json")
    assert r.status_code == 200, f"json export -> {r.status_code}"
    payload = json.loads(r.data.decode("utf-8"))
    assert payload["session"]["session_id"] == sid
    mongo_fr = mongo.frame_results.count_documents({"session_id": sid})
    assert len(payload["frame_results"]) == mongo_fr, (
        f"export frame_results {len(payload['frame_results'])} != mongo {mongo_fr}")
    mongo_tracks = mongo.tracks.count_documents({"session_id": sid})
    assert len(payload["tracks"]) == mongo_tracks
    r2 = qa_client.get(f"/api/session/{sid}/export?format=csv")
    assert r2.status_code == 200
    text = r2.data.decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert "track_id" in rows[0] and "class" in rows[0] and "conf" in rows[0]
    n_dets = sum(len(f.get("detections") or []) for f in payload["frame_results"])
    assert len(rows) == n_dets, f"csv rows {len(rows)} != detections {n_dets}"


def test_qa13_sessions_list_and_detail(qa_client, live_session):
    sid = live_session["session_id"]
    r = qa_client.get("/api/sessions")
    assert r.status_code == 200
    body = r.get_json()
    assert body["ok"] is True
    ids = [s["session_id"] for s in body["sessions"]]
    assert sid in ids
    r2 = qa_client.get(f"/api/session/{sid}")
    assert r2.status_code == 200
    assert r2.get_json()["session"]["session_id"] == sid
    assert r2.get_json()["frame_results_count"] >= 10
    r3 = qa_client.get("/api/session/doesnotexist123")
    assert r3.status_code == 404
    r4 = qa_client.get("/api/evaluations")
    assert r4.status_code == 200
    evals = r4.get_json()["evaluations"]
    assert isinstance(evals, list)
    assert len(evals) >= 1, "no evaluations stored (dev claimed one)"
    # Every listed evaluation id must resolve through its detail route.
    for ev in evals:
        eid = ev.get("eval_id")
        assert eid, f"evaluation doc has no eval_id: {sorted(ev.keys())}"
        rd = qa_client.get(f"/api/evaluation/{eid}")
        assert rd.status_code == 200, f"/api/evaluation/{eid} -> {rd.status_code}"
        assert rd.get_json()["evaluation"]["eval_id"] == eid
    r5 = qa_client.get("/api/evaluation/doesnotexist123")
    assert r5.status_code == 404


# ------------------------------------------------------------ QA-14 config
def test_qa14_config_swap_one_line():
    """Swapping model.weights must be a genuine one-line config change
    that the app picks up — verified with a temp config + copied weights."""
    src_weights = PROJECT_ROOT / WEIGHTS
    swap_weights = PROJECT_ROOT / "models" / "qa_swap_weights.pt"
    temp_config = PROJECT_ROOT / "qa_tests" / "qa_temp_config.yaml"
    try:
        shutil.copyfile(src_weights, swap_weights)
        original = (PROJECT_ROOT / "configs" / "config.yaml").read_text()
        swapped = original.replace(
            'weights: "models/yolo11s_swarm_v4_best.pt"',
            'weights: "models/qa_swap_weights.pt"')
        assert swapped != original, "weights line not found in config.yaml"
        changed = [a for a, b in zip(original.splitlines(), swapped.splitlines())
                   if a != b]
        assert len(changed) == 1, f"more than one line differs: {changed}"
        temp_config.write_text(swapped, encoding="utf-8")
        config = load_config(str(temp_config))
        assert str(config["model"]["weights"]).endswith("qa_swap_weights.pt")
        app = create_app(config)
        app.config["TESTING"] = True
        with app.test_client() as client:
            st = client.get("/api/state").get_json()
            assert st["model"]["status"] == "loaded", f"swap broke model load: {st['model']}"
            assert st["model"]["weights"].endswith("qa_swap_weights.pt")
    finally:
        swap_weights.unlink(missing_ok=True)
        temp_config.unlink(missing_ok=True)


# ------------------------------------------------------------ QA-15 eval
def test_qa15_evaluation_small_slice_and_handcheck(tmp_path):
    """Run the real evaluator on 60 labelled frames (523-582) and verify
    its numbers independently: (a) TP+FN must equal the GT box count per
    class over those frames; (b) an independent IoU matcher on one frame
    must satisfy tp+fp == n_preds and tp+fn == n_gt."""
    out_dir = PROJECT_ROOT / "runs" / "qa_eval"
    res = subprocess.run(
        [sys.executable, "scripts/evaluate.py",
         "--video", "data/raw/demo_eo.mp4",
         "--gt", "data/annotations/demo_eo_gt.json",
         "--start-frame", "523", "--max-frames", "60",
         "--out", str(out_dir)],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, f"evaluate.py failed: {res.stderr[-1000:]}"
    result = json.loads((out_dir / "results.json").read_text())
    assert result["frames_evaluated"] == 60
    assert result["latency"]["infer_ms_mean"] > 0
    assert result["latency"]["wall_clock_fps"] > 0
    # (a) GT totals over frames 523..582, counted straight from the GT file.
    gt = json.loads((PROJECT_ROOT / "data/annotations/demo_eo_gt.json").read_text())
    totals = {"drone": 0, "bird": 0, "clutter": 0}
    for f in range(523, 583):
        for box in gt["gt"].get(str(f), []):
            totals[["drone", "bird", "clutter"][int(box["cls"])]] += 1
    for name, total in totals.items():
        pc = result["per_class"][name]
        assert pc["tp"] + pc["fn"] == total, (
            f"{name}: tp+fn={pc['tp'] + pc['fn']} != GT boxes {total}")
        assert pc["precision"] <= 1.0 and pc["recall"] <= 1.0
    # (b) Independent single-frame match on the first frame in the slice
    # that has >= 1 GT drone box (this slice has exactly 1 drone/frame).
    frame_no = next(f for f in range(523, 583)
                    if sum(1 for b in gt["gt"].get(str(f), []) if int(b["cls"]) == 0) >= 1)
    cap = cv2.VideoCapture(str(PROJECT_ROOT / "data/raw/demo_eo.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, frame = cap.read()
    cap.release()
    assert ok
    det = Detector(PROJECT_ROOT / WEIGHTS, conf=0.35)
    det.load()
    preds = det.predict_frame(frame)
    gt_boxes = gt["gt"][str(frame_no)]
    matched_gt: set[int] = set()
    tp = fp = 0
    for p in preds:
        pb = {"xc": p.xc, "yc": p.yc, "w": p.w, "h": p.h}
        best, best_iou = None, 0.0
        for gi, g in enumerate(gt_boxes):
            if gi in matched_gt or int(g["cls"]) != p.class_id:
                continue
            v = _iou(pb, g)
            if v > best_iou:
                best, best_iou = gi, v
        if best is not None and best_iou >= 0.5:
            tp += 1
            matched_gt.add(best)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    assert tp + fp == len(preds), "matcher arithmetic broken (preds)"
    assert tp + fn == len(gt_boxes), "matcher arithmetic broken (GT)"
    # The frame really has drones, so the model must find at least one.
    assert tp >= 1, f"frame {frame_no}: model matched 0 of {len(gt_boxes)} GT boxes"


# ------------------------------------------------------------ QA-16 misc
def test_qa16_display_filter_and_runs_paths(qa_client):
    r = qa_client.post("/api/display", json={"classes": ["drone"]})
    assert r.status_code == 200
    assert r.get_json()["show_classes"] == ["drone"]
    r = qa_client.post("/api/display", json={"classes": None})
    assert r.status_code == 200
    assert r.get_json()["show_classes"] is None
    # Path traversal on the playback route must be rejected, not served.
    r = qa_client.get("/runs/../../README.md")
    assert r.status_code in (400, 404), f"traversal -> {r.status_code}"
    r = qa_client.get("/runs/no_such_file_xyz.mp4")
    assert r.status_code == 404
    # Bad export format must be a 400, not a crash (needs a real session id).
    sessions = qa_client.get("/api/sessions").get_json()["sessions"]
    assert sessions, "no sessions to test export format with"
    sid = sessions[0]["session_id"]
    r = qa_client.get(f"/api/session/{sid}/export?format=xml")
    assert r.status_code == 400


# ------------------------------------------------------------ QA-17 reconnect
def test_qa17_no_reconnect_after_mongo_returns():
    """REGRESSION / BUG CHECK: an app started while MongoDB is unreachable
    must recover when MongoDB later appears on the same URI. Expected:
    /api/state reports mongodb reachable True after the server comes up.
    Actual (28 Nov 2026): the app only creates its MongoStore at startup
    and never retries, so it stays disconnected until an app restart."""
    import socket
    import subprocess as sp

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    config = load_config()
    config["mongo"] = dict(config["mongo"])
    config["mongo"]["uri"] = f"mongodb://127.0.0.1:{port}"
    app = create_app(config)
    app.config["TESTING"] = True
    with app.test_client() as client:
        st = client.get("/api/state").get_json()
        assert st["mongodb"]["reachable"] is False
        assert client.get("/api/sessions").status_code == 503
        # Bring a real mongod up on that port with a scratch dbpath.
        dbpath = Path("/tmp/qa_mongo_reconnect")
        shutil.rmtree(dbpath, ignore_errors=True)
        dbpath.mkdir(parents=True)
        proc = sp.run(["mongod", "--dbpath", str(dbpath),
                       "--bind_ip", "127.0.0.1", "--port", str(port),
                       "--fork", "--logpath", str(dbpath / "mongod.log")],
                      capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"temp mongod failed to fork: {proc.stdout} {proc.stderr}"
        try:
            deadline = time.time() + 30
            up = False
            while time.time() < deadline:
                try:
                    if MongoClient(f"mongodb://127.0.0.1:{port}",
                                   serverSelectionTimeoutMS=1000).admin.command("ping"):
                        up = True
                        break
                except Exception:
                    time.sleep(1)
            assert up, "temp mongod did not come up on the test port"
            # Same app instance, MongoDB now up: does it recover?
            st2 = client.get("/api/state").get_json()
            assert st2["mongodb"]["reachable"] is True, (
                "BUG (no-reconnect): app started while MongoDB was down "
                "never reconnects once MongoDB returns; only an app restart "
                "restores sessions/export. /api/sessions stays 503.")
            assert client.get("/api/sessions").status_code == 200
        finally:
            sp.run(["mongod", "--dbpath", str(dbpath), "--shutdown"],
                   capture_output=True, timeout=30)
            shutil.rmtree(dbpath, ignore_errors=True)
