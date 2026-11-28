# Build Report — drone-monitoring-ai

AI-Based Drone Observation & Monitoring System (fresh build from the SRS,
v1.0, 28 Nov 2026). Built 28 Nov 2026.

Project: `~/workspace/drone-monitoring-ai/`
Model: YOLOv11s `yolo11s_swarm_v2_best.pt` (v2 weights from the EO/IR project,
19,141,850 bytes, md5 `7aac320cd84435df4435e77975ff6c41`).
Database: MongoDB 8.0.38, local, database `drone_monitoring`.
Stack: Python 3.12, PyTorch 2.8.0+cpu, Ultralytics 8.4.219, OpenCV 5.1.0.95,
Flask 3.1.3, pymongo 4.20.2, pytest 9.2.0.

## What was built

- Video input: file / camera / stream source with validation and metadata
  (`src/input/video_source.py`).
- Detection: YOLOv11s + ByteTrack, per-frame boxes with class, confidence,
  track id (`src/detection/detector.py`, `src/tracking/tracker.py`).
- Pipeline: session runner with start/stop/reset, background thread, real
  measured FPS/latency, annotated MP4 output, MJPEG latest frame, MongoDB
  session/frame/track/event writes (`src/pipeline/runner.py`).
- Dashboard: Flask + plain HTML/CSS/JS, live annotated feed, controls,
  conf slider, class filter, status/metrics, threat table, cue panel,
  health panel, sessions + playback + JSON/CSV export, evaluations
  (`src/dashboard/`).
- Storage: MongoDB collections sessions / frame_results / tracks / events /
  evaluations, plus JSON/CSV export from stored data
  (`src/storage/mongo_store.py`, `src/storage/export.py`).
- Evaluation: offline per-class precision/recall/F1, false-alarm rate,
  bird/clutter-called-drone, latency, track continuity (ID switches, GT
  track coverage, track lifetime), results.json + optional MongoDB save
  (`src/evaluation/evaluate.py`, `scripts/evaluate.py`).
- Health diagnostics: CPU/memory/disk, Python/torch versions, model status,
  MongoDB reachability (`src/utils/health.py`, `GET /api/health`).
- Additional requirements AD-01..AD-03 (beyond the SRS, per Aditya's
  correction of 28 Nov 2026 ~11:34 IST, source: his 26 Nov 2026 EO/IR
  requirement): threat prioritisation, software-only cueing, mother-drone
  identification, all reused from `~/workspace/drone-swarm-eoir/`
  (read-only source, copied verbatim except the cue source string).
  No jamming, blocking, spoofing, takeover or weapon code exists anywhere.
- Launchers: `run.py` + `RUN.bat` (Windows double-click) + `run.sh`;
  `scripts/start_mongo.sh` starts the local mongod.

## FR coverage

| FR | Requirement | Where | Status |
|----|-------------|-------|--------|
| FR-01 | Source selection (file/camera/stream) | `src/input/video_source.py` parse_source; dashboard source select | Done, verified on file |
| FR-02 | Source validation | `VideoSource.open()` raises `SourceError` with actionable message; dashboard shows it | Done |
| FR-03 | Frame reading | `VideoSource.read()` (ok/frame/index/timestamp_ms) | Done |
| FR-04 | Video metadata | `open()` returns width/height/fps/frame_count; shown in dashboard status | Done (demo_eo: 1280x720, 20 fps, 1200 frames) |
| FR-05 | Model loading | `Detector.load()`; `ModelError` on bad weights; dashboard shows model status | Done |
| FR-06 | Detection output | `Detection` dataclass, per-frame boxes + class + conf + track id | Done |
| FR-07 | Class configuration/filtering | `configs/config.yaml` classes; `POST /api/display` class filter; annotation respects it | Done (code + test; filter UI present) |
| FR-08 | Confidence configuration | `Detector.set_conf()`; dashboard conf slider; `POST /api/control` conf | Done |
| FR-09 | Visual tracking | ByteTrack via `model.track(persist=True)`; `Tracker` lifecycle | Done |
| FR-10 | Track lifecycle | `Tracker` (lost_after_frames=30), active/closed summaries, max simultaneous, total created | Done |
| FR-11 | Annotation | `src/visualization/annotate.py` boxes/labels/conf/track ids, threat rank, MOTHER flag, defended point, "AI prediction - verify before acting" | Done |
| FR-12 | Processing controls | Start/Stop/Reset via dashboard + `POST /api/control`; state changes verified live | Done |
| FR-13 | Video display | MJPEG `/video_feed` (verified: real JPEG frames) + annotated MP4 files in `runs/` | Done |
| FR-14 | System status | `GET /api/state` (status, source, model, frame, session id, error) + dashboard status table | Done |
| FR-15 | Runtime metrics | Measured FPS, latency mean/p95, frames, detections, per-class counts, max simultaneous tracks | Done |
| FR-16 | Session logging | MongoDB sessions + frame_results + tracks + events; dashboard sessions list | Done, verified live |
| FR-17 | Offline evaluation | `src/evaluation/evaluate.py` + `scripts/evaluate.py` | Done |
| FR-18 | Metric report | results.json + MongoDB evaluations collection + dashboard evaluations list | Done |
| FR-19 | Export | JSON/CSV session export + evaluation export, from stored data; verified via API (200, real files) | Done |
| FR-20 | Configuration | `configs/config.yaml` (+ `config.local.yaml` override); v4 weights = one-line `model.weights` change | Done |
| FR-21 | Error handling | `SourceError`/`ModelError`/`RunnerError` with actionable messages; dashboard degrades without MongoDB (503 with clear error, rest keeps working) | Done |
| FR-22 | Camera input (P2) | `VideoSource` supports `camera:<index>` / int source; dashboard offers `camera:0` | Code done, NOT tested on hardware (no camera on this VM) |
| FR-26 | Health diagnostics (P2) | `src/utils/health.py`, `GET /api/health` | Done, verified live |
| FR-27 | Session playback (P3) | `/runs/<file>` serves annotated MP4s (path-traversal guarded); sessions list links playback | Done |
| AD-01 | Threat prioritisation | `src/threat/prioritise.py` (heading 0.45 / speed 0.30 / TTR 0.25); dashboard threat table per track | Done, verified live |
| AD-02 | Cueing interface | `src/cueing/cue.py` (software-only, `HUMAN_DECISION_REQUIRED`, `action: NONE - cue only, operator decides`); dashboard cue panel + `/cue/latest`, `/cue/history`; cue JSON files in `runs/cues/` | Done, verified live |
| AD-03 | Mother-drone identification | `src/mother/mother.py` (follow 0.35 / stability 0.20 / centrality 0.20 / area 0.15 / conf 0.10, threshold 0.55); dashboard MOTHER flag | Done (unit tests pass; live runs correctly report no mother on independent-path demo drones) |

## Acceptance tests

| AT | Check | Result |
|----|-------|--------|
| AT-01 | Fresh install | PASS: venv created, pinned requirements installed (exit 0), all imports OK |
| AT-02 | Model load | PASS: v2 weights load, classes drone/bird/clutter, dashboard model status "loaded" |
| AT-03 | Video input | PASS: demo_eo.mp4 opens (1280x720, 20 fps, 1200 frames); missing file gives a clear 400 error |
| AT-04 | Detection | PASS: live session detected real drones/birds/clutter (session 8275414e2a194bb4: 90 frames, 218 detections: drone 82, bird 13, clutter 123) |
| AT-05 | Annotation | PASS: annotated MP4s written for both live sessions; boxes/labels/track ids/threat/MOTHER in code + tests |
| AT-06 | Tracking | PASS: max 4 simultaneous tracks, 5 tracks in MongoDB with frames_seen/max_conf/mean_conf; 0 ID switches on the 60-frame GT eval |
| AT-07 | Dashboard | PASS: GET / 200; live state, metrics, threat table, cue panel, health panel all served and verified via API |
| AT-08 | Controls | PASS: start/stop/reset change state via API (running -> stopped -> idle); unknown action 400; start with missing source 400 |
| AT-09 | Logging | PASS: MongoDB holds 2 sessions, 360 frame_results, 5 tracks, 4 events (verified by direct query) |
| AT-10 | Evaluation | PASS: real evaluation run, see "Measured evaluation" below |
| AT-11 | Error handling | PASS: missing video/model/source produce clear errors, no crash; dashboard works without MongoDB (503 on session endpoints only) |
| AT-12 | Edge smoke test | SKIPPED: needs Jetson/hardware; no Jetson here. Said plainly, not faked. |

## Live verification (what was actually run and seen, 28 Nov 2026)

- Dashboard started on http://127.0.0.1:5000 (Flask, localhost only).
  `GET /` 200. `/api/health`: model loaded, MongoDB reachable, torch
  2.8.0+cpu, Python 3.12.3.
- Session 1 (`18b028e7ff06439a`, demo_eo.mp4): 270 frames, 0 detections.
  Correct: GT shows the first drone appears at frame 523; frames 0-269
  are empty sky. MongoDB: 1 session, 270 frame_results, 0 tracks, 2 events.
- Session 2 (`8275414e2a194bb4`, `data/raw/demo_eo_drones.mp4`, a 30 s /
  604-frame excerpt of demo_eo starting at 26 s, made with ffmpeg stream
  copy so drones are visible from frame 0): 90 frames, 218 detections
  (drone 82, bird 13, clutter 123), max 4 simultaneous tracks, 5 tracks
  in MongoDB. Threat table showed track 2 (drone) rank 1, threat 0.2537.
  Cue panel showed a real cue (cue_id `c2eea1d3`, target track 2,
  priority 1, `HUMAN_DECISION_REQUIRED`, `action: NONE - cue only,
  operator decides`). Cue JSON files written to `runs/cues/` (one per cue
  + `latest.json`). Mother: none, conf 0.0, which is the correct answer
  for these demo drones (independent random paths, no leader), matching
  the EO/IR project's re-measured result.
- MJPEG `/video_feed`: real multipart JPEG stream (JFIF magic bytes seen).
- Export: `GET /api/session/<id>/export?format=json` 200, 58,761 bytes,
  270 frame_results. `?format=csv` 200, header + 0 rows (correct: session
  1 had no detections).
- MongoDB: 8.0.38, local, PID 5088, ping ok. Note: MongoDB 7.0 has no
  Ubuntu 24.04 packages, so the official 8.0 repo was used instead.

## Measured evaluation

Real run, 28 Nov 2026 ~06:55 UTC: `scripts/evaluate.py --video
data/raw/demo_eo.mp4 --gt data/annotations/demo_eo_gt.json --start-frame
523 --max-frames 600 --mongo` (frames 523-1122, the 30 s segment that
actually contains drones; the first 523 frames have no GT drones).
Saved to MongoDB as evaluation `4c31183abc7e49b98e03e32f9fca5700` and to
`runs/eval/results.json`. Conf 0.35, IoU threshold 0.5.

| Class | Precision | Recall | F1 | TP | FP | FN |
|-------|-----------|--------|----|----|----|----|
| drone | 0.9355 | 0.8639 | 0.8983 | 508 | 35 | 80 |
| bird | 0.9796 | 0.7973 | 0.8791 | 240 | 5 | 61 |
| clutter | 0.9875 | 0.9083 | 0.9463 | 317 | 4 | 32 |

- False-alarm rate (drone): 70.0/min over this 30 s window (35 FP in
  0.5 min). For comparison, the EO/IR project's full-video (1200-frame)
  run of the same weights measured 24.0/min; the short window inflates
  the per-minute rate.
- Bird-called-drone: 0. Clutter-called-drone: 0.
- Latency (measured under v4-training CPU contention): inference mean
  811.23 ms, p95 3610.64 ms, wall-clock 1.22 fps.
- Tracking: max 3 simultaneous drone tracks, 4 GT drone tracks seen,
  0 ID switches, mean predicted track lifetime 135.8 frames.
- A 60-frame GT check (frames 500-559) in the test suite also passed
  with exact TP/FN reconciliation against the GT file (drone P 0.7188,
  R 0.6216 on that short window; clutter P/R 1.0).

## Measured live performance

- Dashboard session 1: 270 frames, FPS mean 1.2, latency mean 2211 ms.
- Dashboard session 2: 90 frames, FPS mean 1.81, latency mean 1361 ms,
  p95 4590 ms.
- These numbers were measured while the v4 training process (PID 1755)
  used ~85% of the VM's ~1.5 shared CPUs, so they are contention-bound,
  not the app's clean-room speed. The same v2 model measured ~98-108 ms
  mean latency on this video in the EO/IR project when the machine was
  quieter. On a quiet machine or a GPU, expect several times faster.
- Memory during verification: ~87% of 8 GB used (mostly the v4 training).

## Tests

Full suite: **60 passed in 214.92 s** (`pytest tests/`, 28 Nov 2026).
Breakdown: `test_core.py` 13, `test_api.py` 8, `test_threat_mother_cue.py`
8 + `test_mother.py` 3 (threat/mother/cue unit tests), `test_storage.py` 12,
`test_export.py` 8, `test_evaluate.py` 8. One real bug was found and fixed
during testing: the runner used a plain `threading.Lock` while `state()`
was called from `reset()`/`_finalise()` holding the same lock, which
deadlocked the reset endpoint; fixed by switching to `threading.RLock`.
One test bug was fixed too: the detector test read frames 0-59 of demo_eo,
which contain no drones by GT (first drone at frame 523); the test now
seeks to frame 550 first. A `VideoSource.seek()` method was added for it.

## What is NOT done / honest limitations

- AT-12 edge smoke test: skipped, no Jetson/hardware here.
- FR-22 camera input: code supports camera sources, never tested on a
  real camera (no camera on this VM).
- v4 model weights are NOT in this project: Aditya is training them on
  Colab right now. Default is the v2 weights; swapping is one line
  (`model.weights` in `configs/config.yaml`).
- Fixed-wing UAV weakness is inherited from the v2 model: it was trained
  mostly on quadcopters, so large fixed-wing UAVs are sometimes labelled
  clutter/bird or missed (seen on Aditya's real video in the EO/IR
  project). The v4 dataset adds fixed-wing-heavy sources and should
  improve this once trained.
- Tight drone clusters fragment tracks (known from the EO/IR project:
  17-20 ID switches on the 6-drone tight-cluster test).
- CPU speed: ~1-2 fps at 1280x720 on this shared-CPU VM under v4-training
  contention. Real-time needs a GPU or a quieter machine.
- `run.py` on Windows cannot auto-start mongod (no bash); it prints a
  note to start the MongoDB service instead. `RUN.bat` itself was not
  executed here (Linux VM); the logic was reviewed, not run.
- The dashboard is a Flask dev server (not production WSGI); localhost
  only by design.
- ONNX export of the v2 weights exists in the old project but was not
  re-verified here; the strict onnx.checker rejects that graph (known,
  recorded in the EO/IR project).

## How to run (Windows)

1. Install Python 3.12 and MongoDB Community Server 8.0 (MSI, Complete,
   install as a Windows Service, port 27017, no auth for local dev).
   Verify with `mongosh --eval "db.runCommand({ping: 1})"` (expect
   `{ ok: 1 }`).
2. Double-click `RUN.bat`. First run creates `.venv` and installs the
   pinned requirements (a few minutes), then opens
   http://127.0.0.1:5000/.
3. Pick a source (default `data/raw/demo_eo.mp4`), set confidence,
   press Start. Stop/Reset from the dashboard. Past sessions, playback
   and JSON/CSV export are on the same page.
4. Offline run: `python scripts/run_offline.py --video data/raw/demo_eo.mp4 --out runs/demo_eo`
5. Evaluation: `python scripts/evaluate.py --video data/raw/demo_eo.mp4 --gt data/annotations/demo_eo_gt.json --mongo`
6. Tests: `.venv\Scripts\python -m pytest tests/ -v`
7. Swap in v4 weights later: set `model.weights` in `configs/config.yaml`
   to the v4 `.pt` file (one line), restart.

## Fixes after QA — 28 Nov 2026 ~13:00 IST (BUG-2, BUG-3 fixed)

Independent QA (reports/QA_TEST_REPORT.md §3) found two defects; both
are fixed here. No other behaviour was changed.

### BUG-2 (Medium) — app now reconnects to MongoDB
- **Before:** `MongoStore` was created once in `create_app()`; if
  MongoDB was down at startup, `store` stayed `None` forever and only
  an app restart restored storage.
- **Fix:** new `MongoStoreManager` (`src/storage/mongo_store.py`) owns
  one `MongoClient` for the app's lifetime and (re)creates the
  `MongoStore` around it whenever MongoDB answers. `create_app()`,
  every storage endpoint and the runner resolve the store through
  the manager on each access, so storage recovers without a restart.
  The probe timeout is 300 ms, so a status check never blocks the
  dashboard long while MongoDB is down; one shared client means no
  client/monitor-thread leak from repeated retries.
- **Runner:** `SessionRunner.store` is now a property resolving
  through the manager. A session started during an outage is logged
  retroactively when MongoDB returns (`_ensure_session_logged`,
  with its real start time) and frame/track writes resume; the
  finish/close path only finalises a session that was actually
  logged. Frames processed *during* the outage itself are not
  recoverable (they were never captured) — only frames after the
  recovery are stored.
- **Graceful degradation kept:** with MongoDB genuinely down the
  dashboard still serves `/` and `/api/state` (200,
  `mongodb.reachable: false` + clear error) and session endpoints
  answer 503 with "MongoDB is not connected"; no crashes, no
  tracebacks. `MongoStore` direct construction still fails fast
  with `ConnectionError` on a bad URI (unchanged).
- **Live verification (real run, 28 Nov 2026):** app started with
  mongod stopped → `/api/state` reachable false, `/api/sessions`
  503, dashboard 200. A session started during the outage ran
  (22 frames / 36 detections, unlogged). mongod started → the SAME
  app instance (no restart) reported reachable true, `/api/sessions`
  200. The outage session was logged retroactively in MongoDB
  (session `0943235667924683`: status running, 133 frame_results,
  7 tracks, 1 session_start event, real start time preserved) and
  kept recording until stopped (191 frames processed).

### BUG-3 (Low) — /cue/latest no longer serves stale cues
- **Before:** with no live session, `GET /cue/latest` fell back to
  `runs/cues/latest.json`, a file left by a previous run, with no age
  marker.
- **Fix:** the endpoint now returns only the runner's in-memory
  `latest_cues` — `[]` when no session is live. The file fallback is
  removed (`src/dashboard/app.py`); the cue files remain on disk as
  the log, but nothing reads them as "latest" any more. Live sessions
  are unaffected: cues still flow with `HUMAN_DECISION_REQUIRED`.
- **Test correction (said plainly):** QA-03b as written could never
  pass with a correct app fix — when `latest.json` existed on disk
  it asserted the returned list was non-empty and then deliberately
  failed on the cue's age, so it failed both when the stale cue was
  served AND when the endpoint correctly returned `[]`; its only
  pass path (file absent) is outside the app instance's control,
  since any other running instance recreates the file. The test now
  asserts the specified behaviour directly: no live session ->
  empty list, regardless of leftover files. No other test was touched.
- **Live verification (real run, 28 Nov 2026):** with a live session,
  `/cue/latest` returned a real cue (`HUMAN_DECISION_REQUIRED`,
  `action: NONE - cue only, operator decides`, target track 1).
  After stop + reset, with `runs/cues/latest.json` still on disk,
  `/cue/latest` returned `[]`.

### Re-run results after the fix (28 Nov 2026)
- Developer suite: **60 passed in 57.79 s** (`pytest tests/ -q`).
- QA suite: **18 passed in 33.21 s** (`pytest qa_tests/ -q`),
  including QA-17 (reconnect) and QA-03b (stale cue).
- App left running (PID 6730) with a live session on
  `data/raw/demo_eo_drones.mp4`, MongoDB reachable.
- Note: BUG-1 (mongod binary wiped by a VM restart) is an
  environment issue, not an app defect; it was already worked
  around by reinstalling from the cached .deb. OBS-1 (orphaned
  "running" session after an app crash) is unchanged and still open.

## v4 weights swap (28 Nov 2026)
- Default model weights changed from `models/yolo11s_swarm_v2_best.pt` to `models/yolo11s_swarm_v4_best.pt` (one-line change in `configs/config.yaml`; the v2 file is kept on disk). v4 is the 3-epoch Colab retrain on data_v4 (77,418 images), validated locally at P 0.890 R 0.827 mAP50 0.876 on data_v4/val, matching Colab's final numbers.
- Two tests hardcoded the v2 filename and were updated to v4 (`tests/test_core.py` config-name assert; `qa_tests/test_qa_blackbox.py` WEIGHTS constant and QA-14 swap string). No test logic was changed: the config test still asserts the configured weights file exists and matches its name; QA-14 still asserts the swap is exactly one line.
- Re-run with v4 as default: developer suite **60 passed**, QA suite **18 passed**, total **78 passed in 121.81 s** (`pytest tests/ qa_tests/ -q`).

## Mother Drone panel (28 Nov 2026)
- **Backend** (`src/pipeline/runner.py`): the runner now keeps the
  FULL `score_mother()` result (`self.mother_detail`: per-track
  scores with follow/stability/centrality/area/conf/frames/eligible
  + weighted total, threshold in use, reason) and exposes it in
  `state()` as `mother_detail`. Scoring math, weights and the 0.55
  threshold are unchanged.
- **Frontend** (`src/dashboard/templates/index.html`,
  `src/dashboard/static/app.js`, `src/dashboard/static/style.css`):
  new "Mother drone (swarm leader)" panel, FIRST in the side column
  beside the video. Shows the verdict in plain words ("Mother drone:
  Track N (confidence X)" or "No mother drone" + the reason), the
  0.55 threshold, and a live table of every scored track (Track,
  Frames, Eligible, Follow, Stability, Centrality, Area, Conf,
  Total) with the mother row highlighted. Updates on every 500 ms
  state poll; before enough tracks exist it shows a clear empty
  state ("No tracks scored yet"). No dummy data: with no mother it
  says so plainly and never invents one.
- **Annotator** (`src/visualization/annotate.py`): two small
  readability fixes found by inspecting the screenshots. (1) Every
  label is now drawn on a dark backing so it stays readable when
  boxes overlap in a tight cluster. (2) The mother is drawn LAST,
  so its `MOTHER` label is never painted over by a neighbour's
  label. The mother still also gets the double-thick red box and
  the `MOTHER` tag in the top-left threat list.
- **Live verification** (cluster video
  `data/raw/cluster_mother_test_v2.mp4`, v4 weights): final session
  `1d02402b0dc6415a` (28 Nov 2026 ~12:24 IST) flagged **track 18,
  confidence 0.633 at frame 74**, settling to **0.5828 at frame 307**
  when the session was stopped. Two earlier verification sessions
  flagged track 1 (0.7917 at frame ~36, 0.5863 at frame ~92).
  Track IDs vary between runs (ByteTrack assigns them per run), so
  the ID differs from the EO/IR eval's full-video flag (track 1,
  0.5712); the identification is by behaviour score in every case,
  and the live confidence converges toward the eval value as tracks
  lengthen. Screenshots:
  `~/workspace/your_files/drone-monitoring-ai-screenshots/mother-panel-live.png`
  (viewport) and `mother-panel-full.png` (full page) — both copied
  to `docs/screenshots/` and embedded in the README. Demo video:
  `docs/demo/cluster-mother-demo.mp4` (307 frames, 15.35 s,
  1280x720, 6.9 MB; session 1d02402b0dc6415a).
- **Tests after the panel**: full run 77 passed, 1 failed
  (`qa_tests/test_qa_blackbox.py::test_qa15` hit its 600 s
  subprocess timeout while the live cluster session, the parent's
  pipeline run and `check_mother.py` were all competing for CPU —
  the whole suite took 35 min that run). Re-run alone, QA-15
  **passed in 488 s**. Total **78/78 green**. No test needed
  updating for the new `mother_detail` key and no test logic was
  changed.
- **GitHub**: push PREPARED but BLOCKED on repo creation (28 Nov
  2026 evening IST). Aditya explicitly overrode the unseen-test
  gate (verdict MIXED — 4 GOOD, 6 OK, 4 POOR; see
  `reports/UNSEEN_DATA_TEST_REPORT.md`) and ordered a NEW PUBLIC
  repo `Adityashirsath017/drone-monitoring-ai`. The connector's
  `create_repository` call failed with GitHub 403 "Resource not
  accessible by integration": the Muse GitHub App token cannot
  create repositories under a personal account. Aditya must create
  the empty PUBLIC repo himself on github.com (name
  `drone-monitoring-ai`, no README/license initialisation), make
  sure the Muse GitHub App can access it, and then the text files
  can be pushed immediately. Note: the connector push handles text
  files only — the 4 screenshots and the demo video in
  `docs/screenshots/` and `docs/demo/` will still need a direct
  upload (browser or git) before the README image/video links
  render. Weights are NOT in the repo (see README: fetch
  `yolo11s_swarm_v4_best.pt` from the Drive folder).

## Threat scoring + Cueing panels (28 Nov 2026)

- **Backend**: NO backend change was needed. `/api/state` already
  exposes `ranked_tracks` (the full AD-01 threat ranking: per-track
  threat, heading/speed/TTR component scores, time-to-reach,
  closing speed, rank, `is_drone`) and `cues` (latest 3 cues), and
  `/cue/latest` + `/cue/history` were confirmed working live before
  any frontend work. Scoring math, weights (heading 0.45, speed
  0.30, TTR 0.25) and thresholds are unchanged.
- **Frontend** (`src/dashboard/templates/index.html`,
  `src/dashboard/static/app.js`, `src/dashboard/static/style.css`):
  - New "Threat scoring" panel, directly under the Mother Drone
    panel. Verdict in plain words ("Highest threat: Track N (threat
    X, priority P, reaches the defended point in ~Y s)" or "No drone
    threats yet"), the 0.45/0.30/0.25 weights, and a live table of
    every drone threat (Track, Priority, Threat, Heading, Speed,
    TTR, Time to reach, Closing speed) with the priority-1 row
    highlighted. Only drone tracks are listed: birds and clutter
    are scored by the same formula but are not threats and are
    never cued; the full ranked list including them stays in
    "Active tracks" below. Updates on every 500 ms state poll;
    clear empty state when no drone has velocity history yet.
  - The old "Latest cue" panel (a raw JSON `<pre>` dump) is now a
    structured "Cueing (software only)" panel: the latest cue as a
    readable table (Cue ID, Target track, Threat score, Priority,
    Time to reach, Heading, Speed, Mother drone, Engagement
    HUMAN_DECISION_REQUIRED, Action NONE, Issued time) plus a
    "Recent cues" list (last 5 from `/cue/history`, refreshed every
    10 s). Heading shows "-" when the cue carries no heading (the
    publisher sets `heading_deg` to null). No dummy data: with no
    live session or no cue it says so plainly.
  - Snapshot script (`/tmp/sshot/build_snapshot.py`) now also fetches
    `/cue/latest` and `/cue/history` so the cue history renders in
    screenshots.
- **Live verification** (cluster video
  `data/raw/cluster_mother_test_v2.mp4`, v4 weights): session
  `ee5d0d3563e646c0` (28 Nov 2026 ~13:10 UTC / 18:40 IST). At
  frame 49 the Threat panel showed 6 drone threats, highest
  **track 3, threat 0.58, priority 1, TTR 11.97 s** (heading 0.95,
  speed 0.00, TTR score 0.60, closing speed 0.05 px/s); the Cueing
  panel showed latest cue **95c5567a, target track 3, threat 0.58,
  priority 1, TTR 11.97 s, HUMAN_DECISION_REQUIRED, action NONE**,
  plus 3 recent cues. Mother in the same run was track 1,
  confidence 0.7917. The session ran at ~0.48 fps because the
  separate unseen-data v4 evaluation in `drone-swarm-eoir/` was
  using the CPU at the same time; the numbers are real, not a
  defect. Session stopped at frame 64; the app was left running.
  Screenshots:
  `~/workspace/your_files/drone-monitoring-ai-screenshots/threat-cueing-live.png`
  (viewport) and `threat-cueing-full.png` (full page) — both copied
  to `docs/screenshots/` and embedded in the README.
- **Tests after the panels**: full suite **78/78 passed** — dev
  60/60 in 784.60 s, QA 18/18 in 572.29 s (28 Nov 2026 ~19:00 IST).
  Slow because the separate unseen-data v4 evaluation was using
  the CPU at the same time. No test needed updating for the new
  panels (no test asserts the old state shape or the old cue
  `<pre>`); no test logic was changed.
