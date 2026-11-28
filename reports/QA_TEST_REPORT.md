# QA Test Report — drone-monitoring-ai

**Tester:** independent QA (not the developer)
**Date:** 28 Nov 2026, ~07:00–07:35 UTC (12:30–13:05 IST)
**Project:** `~/workspace/drone-monitoring-ai/` — AI-Based Drone Observation &
Monitoring System (Flask backend + HTML dashboard + MongoDB + YOLOv11s)
**Report:** `reports/QA_TEST_REPORT.md` (this file)
**QA tests:** `qa_tests/test_qa_blackbox.py` (18 tests, black-box, real model /
real videos / real MongoDB, no mocks)

## Verdict

**The build works.** 16 of 18 independent QA tests pass. The dashboard serves,
the live pipeline detects and tracks real drones, MongoDB stores sessions /
frames / tracks / events, exports match the database, the evaluator's numbers
are real and its FN accounting is exactly correct, and the one-line config
swap genuinely works. The developer's BUILD_REPORT.md claims I spot-checked
all held up (see §5).

**2 real defects found** (both have failing regression tests in `qa_tests/`):
1. **BUG-2 (Medium)** — the app never reconnects to MongoDB if MongoDB was
   down at startup; only an app restart fixes it.
2. **BUG-3 (Low)** — `GET /cue/latest` serves a stale cue from a previous
   run when no session is live, with no age marker.

Plus one environment defect (BUG-1) and one minor observation (OBS-1) below.
Nothing found blocks normal use when MongoDB is up before the app starts.

## 1. Environment and method

- VM: shared-CPU Linux VM (1.5 CPU, 6 GB). The v4 training job
  (`yolo11s_swarm_v4`, PID 1913 after a reboot) ran throughout QA and
  competed for CPU; QA live sessions still measured 3.8–4.7 fps.
- **VM restarted mid-QA (~07:12 UTC, uptime 0 min).** It killed QA run 1
  (SIGTERM, no output) and wiped the mongod binary (see BUG-1). All QA
  results below are from the re-runs after recovery.
- MongoDB 8.0.38, dbpath `data/mongodb`, port 27017, database
  `drone_monitoring`. Data files survived the restart; the server binary
  did not (parent reinstalled it from the cached .deb; mongod PID 3744).
- Model: `models/yolo11s_swarm_v2_best.pt` (19,141,850 bytes), conf 0.35.
- I did NOT trust BUILD_REPORT.md: every claim below was re-run by me.

### Commands run

```bash
# Existing developer suite (my own run)
.venv/bin/python -m pytest tests/ -q
# -> 60 passed in 194.11s

# Independent QA suite (run 2, after fixes; run 1 was killed by the VM restart)
.venv/bin/python -m pytest qa_tests/ -v
# -> 2 failed, 16 passed in 26.06s

# QA evaluation (60 labelled frames, 523-582)
.venv/bin/python scripts/evaluate.py --video data/raw/demo_eo.mp4 \
  --gt data/annotations/demo_eo_gt.json --start-frame 523 --max-frames 60 \
  --out runs/qa_eval
```

## 2. Results table

| # | Area | Test | Result |
|---|------|------|--------|
| QA-01 | Dashboard | `GET /` 200, real HTML, "AI prediction" label present | PASS |
| QA-02 | Health | `GET /api/health` 200, model loaded, MongoDB reachable, CPU/mem/disk present | PASS |
| QA-03 | State | `GET /api/state` idle, model loaded, classes drone/bird/clutter | PASS |
| QA-03b | Cues | `GET /cue/latest` with NO live session | **FAIL — BUG-3 (stale cue)** |
| QA-04 | Errors | Start with missing video file → 400, clear error, no traceback, app stays idle | PASS |
| QA-05 | Errors | Unknown control action → 400 "unknown action", no traceback | PASS |
| QA-06 | Errors | Bad `model.weights` → health shows model error; start → 400 "model is not loaded" | PASS |
| QA-07 | Live session | Start on `demo_eo_drones.mp4`, ≥10 frames, detections > 0, drones found, metrics > 0 | PASS |
| QA-08 | MJPEG | `GET /video_feed` → multipart stream, real JPEG bytes (`--frame`, JFIF magic) | PASS |
| QA-09 | Cues live | Cues produced for live drones, `engagement=HUMAN_DECISION_REQUIRED`, `action=NONE...` | PASS |
| QA-10 | Annotated video | Stop → annotated MP4 exists, opens in OpenCV, 1280×720, frame count = processed (±1), pixels differ from raw frame (boxes drawn) | PASS |
| QA-11 | MongoDB direct | Direct pymongo: session doc, frame_results with detection fields, tracks, session_start/stop events | PASS |
| QA-12 | Export | JSON export frame_results/tracks counts == MongoDB counts; CSV rows == detection count | PASS |
| QA-13 | Sessions/evals | `/api/sessions` lists the QA session; detail 200; unknown id 404; evaluations list + every listed eval_id resolves via `/api/evaluation/<id>` | PASS |
| QA-14 | Config | One-line `model.weights` swap (temp config + copied weights) loads and is picked up; exactly 1 line differs | PASS |
| QA-15 | Evaluation | 60-frame eval + independent hand-check (see §4) | PASS |
| QA-16 | Misc | Display filter set/clear; `/runs/../../README.md` rejected; missing file 404; bad export format 400 | PASS |
| QA-17 | Reconnect | App started with MongoDB down, then MongoDB comes up | **FAIL — BUG-2 (no reconnect)** |

Existing developer suite (re-run by QA): **60 passed in 194.11s** — confirms
the developer's "60/60" claim.

QA live sessions measured (real, this run):
- Run 1: session `e00dd712870f4221`, 16 frames, 24 detections (16 clutter,
  8 drone), fps_mean 3.77, latency mean 467.89 ms, 2 tracks, mother none
  (correct — demo drones fly independent paths).
- Run 2: session `e2299bf560944795`, 11 frames, 14 detections (11 clutter,
  3 drone), fps_mean 4.68, latency mean 339.49 ms, 2 tracks.

## 3. Bug reports

### BUG-1 — mongod binary missing after VM restart (Environment, High for this VM)
- **Severity:** High (on this VM) — without it, no sessions, no export, no
  evaluations; the dashboard degrades to 503s on storage endpoints.
- **Repro:** Restart the VM → `which mongod` prints nothing;
  `bash scripts/start_mongo.sh` → `nohup: failed to run command 'mongod':
  No such file or directory`. The apt source
  `/etc/apt/sources.list.d/mongodb-org-8.0.list` is gone too.
- **Root cause:** system files outside `$HOME` are ephemeral on this VM and
  are wiped by a VM restart. The MongoDB 8.0 install (done by the developer
  at ~06:00 UTC) did not survive the ~07:12 UTC restart. The database files
  in `data/mongodb/` DO survive; only the server binary is lost.
- **Expected:** `start_mongo.sh` starts mongod (or fails with a clear
  "MongoDB is not installed, see README" message).
- **Actual:** bare `nohup: failed to run command 'mongod'` error.
- **Workaround used:** parent reinstalled `mongodb-org-server 8.0.38` from
  the cached .deb in `/var/cache/apt/archives`; mongod PID 3744 on the same
  dbpath, all 5 collections recovered (sessions 3, frame_results 360,
  tracks 5, events 5, evaluations 1 at that point).
- **Note for the operator:** on Windows this does not apply (MongoDB is a
  Windows Service there). On this VM, every restart needs a reinstall
  unless the binary is placed under `$HOME` or the install is scripted.

### BUG-2 — app never reconnects to MongoDB (Medium)
- **Severity:** Medium — any mongod outage/restart after app start silently
  stops all session storage until the app is restarted.
- **Repro (manual, observed live):**
  1. Start the dashboard while mongod is down (app PID 1815).
  2. `GET /api/state` → `mongodb: {reachable: false, error: "Could not
     connect to MongoDB ... Connection refused"}`; `GET /api/sessions` → 503
     `{"error": "MongoDB is not connected"}`.
  3. Start mongod (PID 3744, ping ok, 5 collections present).
  4. Same app instance, minutes later: `/api/state` still
     `reachable: false`, `/api/sessions` still 503.
  5. Restart the app (PID 4228): `/api/state` → `reachable: true`,
     `error: null`; `/api/sessions` → 200, 3 sessions.
- **Repro (automated):** `test_qa17_no_reconnect_after_mongo_returns` —
  app pointed at an empty port, then a real temporary mongod is forked on
  that port with a scratch dbpath; the same app instance still reports
  `reachable: false` and 503.
- **Expected:** the app retries/recreates its MongoDB connection (or at
  least re-pings on `/api/state` and session endpoints) so storage recovers
  without an app restart.
- **Actual:** `MongoStore` is created once in `create_app()`; on ping
  failure `store` is set to `None` forever.
- **Impact:** a session running during a mongod outage records nothing
  (the runner logs `MongoDB write failed` only in `state().error`); the
  operator sees a healthy-looking dashboard with silently missing history.
- **Suggested fix:** lazy store creation with retry on each storage access,
  or a periodic background re-ping that rebuilds the store when MongoDB
  returns.

### BUG-3 — `/cue/latest` serves a stale cue with no live session (Low)
- **Severity:** Low (display-only; cues are software-only and the human
  decides) — but an operator can mistake an old target position for a
  current one.
- **Repro:** with NO live session in the app, `GET /cue/latest` returns the
  cue from `runs/cues/latest.json`, a file left by a previous run.
  Observed twice: the developer's session file (~90 min old at first check)
  and, in QA run 2, a cue 1.3 min old from QA run 1's finished session —
  both returned with no age marker and no indication that no session is live.
- **Expected:** no live session → empty list (or the cue with its age and a
  "stale / previous session" flag).
- **Actual:** the previous run's cue is returned as if it were the latest.
- **Suggested fix:** return only in-memory `runner.latest_cues`, or include
  `age_s` / `stale: true` when serving the file fallback.

### OBS-1 — sessions orphaned as "running" if the app dies mid-session (Low)
- Observed session `716829667a364311` (started 07:11:25 UTC, the QA run 1
  session killed by the VM restart): `status: "running"`, `frames_processed:
  0`, `ended_at: null`, still listed as running after the app died. There
  is no heartbeat, timeout, or startup cleanup that marks such sessions
  finished/abandoned. Cosmetic data-hygiene issue only.

## 4. Evaluation verification (QA-15, independent hand-check)

QA ran the real evaluator on 60 labelled frames (523–582) of demo_eo.mp4:

| Class | Precision | Recall | F1 | TP | FP | FN |
|-------|-----------|--------|----|----|----|----|
| drone | 0.8364 | 0.7667 | 0.8000 | 46 | 9 | 14 |
| bird | 1.0000 | 0.3793 | 0.5500 | 11 | 0 | 18 |
| clutter | 1.0000 | 0.8590 | 0.9241 | 67 | 0 | 11 |

False-alarm rate 180.0/min (9 FP in a 3.0 s window — the short window
inflates the per-minute rate; the developer's 600-frame run measured
24.0/min on the same weights). Bird/clutter-called-drone: 0. Latency
infer mean 213.61 ms, p95 295.33 ms, wall 4.6 fps. Tracking: max 1
simultaneous drone track, 0 ID switches. Full JSON:
`runs/qa_eval/results.json`.

**Hand-check (a) — FN accounting:** GT box totals counted straight from
`data/annotations/demo_eo_gt.json` for frames 523–582 are drone 60, bird 29,
clutter 78 — exactly equal to the evaluator's TP+FN per class (46+14, 11+18,
67+11). The FN-counting bug the developer fixed is genuinely fixed.
**Hand-check (b) — matcher:** an independent IoU matcher (own code, not
`src/`) on one frame with a GT drone verified `tp+fp == n_preds` and
`tp+fn == n_gt`, and the model matched the drone on that frame.

Spot-check of the developer's 600-frame claim: `runs/eval/results.json`
on disk (drone P 0.9355 / R 0.8639, 0 ID switches, 600 frames) matches
BUILD_REPORT.md, and the MongoDB evaluation document with
`eval_id 4c31183abc7e49b98e03e32f9fca5700` holds the same numbers.

## 5. BUILD_REPORT.md claims — spot-check

| Claim | QA check |
|---|---|
| 60/60 tests pass | Re-ran: 60 passed in 194.11s. CONFIRMED |
| FR-01..FR-21, FR-26, FR-27 Done | Core paths exercised by QA-01..QA-16. CONFIRMED for the tested paths |
| AD-01 threat / AD-02 cueing / AD-03 mother | Threat table + cues verified live (QA-09); mother correctly none on independent-path demos. CONFIRMED |
| 600-frame eval drone P 0.9355 R 0.8639, 0 ID switches | results.json on disk + MongoDB eval doc match. CONFIRMED |
| AT-09: 2 sessions, 360 frame_results, 5 tracks, 4 events | Direct MongoDB count before QA sessions matched exactly. CONFIRMED |
| MongoDB 8.0.38 local | Binary was present at build time; see BUG-1 for the restart caveat |
| v4 weights = one-line config change | QA-14 proves it with a temp config + copied weights. CONFIRMED |
| Dashboard works without MongoDB (503 on session endpoints only) | Observed live on app PID 1815: `/` and `/api/state` served, `/api/sessions` 503. CONFIRMED (but see BUG-2: it never recovers without restart) |

## 6. Not tested

- Camera input (FR-22) — no camera on this VM (report says the same).
- Jetson / TensorRT / AT-12 — no Jetson hardware (report says the same).
- Windows `RUN.bat` — Linux VM; logic reviewed, not executed.
- `/video_feed` with no live session — the generator waits forever for the
  first frame by design; not probed (would hang the client).
- Load/stress, concurrent sessions, auth (none by design; localhost only).
- The `export_session_csv` fixed filenames (`frame_results.csv`,
  `tracks.csv` in `runs/exports/`) overwrite on every export — noted,
  not tested for concurrency.

## 7. QA process notes

- Three failures in QA run 1 were MY test bugs, not app bugs, and were
  fixed in `qa_tests/` before the re-run: `detections_total` and
  `per_class_counts` live under `metrics`/`summary`, not at the top level
  of the state/session documents; and the eval slice (523–582) has exactly
  1 GT drone per frame, so the hand-check frame picker needed `>= 1`, not
  `>= 2`. The re-run then passed all three.
- QA-03b and QA-17 are intentionally failing regression tests: they assert
  the DESIRED behaviour, so they fail while BUG-3/BUG-2 exist and will pass
  when fixed. No `src/` code was modified at any point.
