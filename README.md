# Drone Monitoring AI

AI-based drone observation and monitoring system. Processes recorded
EO/IR video (or a local camera), detects and classifies objects
(drone, bird, clutter) with a YOLOv11-small model, maintains visual
track IDs with ByteTrack, ranks drone tracks by threat
(heading/speed/time-to-reach), identifies a predicted swarm leader
(mother drone), and shows everything on a local operator dashboard
with session logging in MongoDB.

**Scope note.** This project implements the Software Requirements
Specification `Drone_Monitoring_AI_SRS.pdf` v1.0 (FR-01..FR-21,
FR-22 camera, FR-26 health diagnostics, FR-27 session playback)
**plus** three additional requirements from the project owner
(Aditya, 26 Nov 2026 EO/IR requirement and 28 Nov 2026 correction):
AD-01 threat prioritisation, AD-02 software-only cueing, AD-03
mother-drone identification. These are scoring and messaging only:
every cue carries `engagement: HUMAN_DECISION_REQUIRED` and the
engagement decision always stays with the human operator.

**Out of scope (never built here):** jamming, blocking, spoofing,
takeover, weapon/countermeasure control, autonomous engagement.
All dashboard results are labelled as AI predictions, never as
confirmed facts. The dashboard binds to localhost by default and
all processing is local; nothing is uploaded.

## Quick start

### Windows (recommended for the operator)
1. Install Python 3.12 (python.org) and MongoDB Community Server
   (see "MongoDB setup" below). Make sure `python` is on PATH.
2. Double-click `RUN.bat`. First run creates `.venv` and installs
   dependencies (a few minutes, needs internet), then opens
   http://127.0.0.1:5000/ in the browser. MongoDB must already be
   running as a Windows Service (installed in step 1); if it is not,
   the dashboard still opens but sessions are not stored.
3. Pick a video (demo EO video is the default), press **Start**.

### Linux / macOS
```bash
bash run.sh            # same as RUN.bat, or:
python3 run.py --no-browser
```

### Manual
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/start_mongo.sh        # if mongod is installed
.venv/bin/python -m src.dashboard.app
```

### Model weights (required, not in this repo)

The trained weights are **not** tracked in git (see `.gitignore`).
Before the first run, copy `yolo11s_swarm_v4_best.pt` (YOLOv11-small,
v4, 3 epochs on data_v4, 19 MB) into `models/`. It is in the project
Drive folder "drone dataset":
https://drive.google.com/drive/folders/1bNcRwv-8i1D4iMnqri5qjrB6fRJIZjx-
Without it the dashboard reports "model weights not found". The v2
weights (`yolo11s_swarm_v2_best.pt`) also work; change `model.weights`
in `configs/config.yaml` to swap back.

## MongoDB setup

The app stores sessions, frame results, track summaries, events and
evaluation reports in MongoDB (database `drone_monitoring`, no auth
for local development).

- **Windows:** download MongoDB Community Server 8.0 MSI from
  mongodb.com, choose "Complete", install as a Windows Service with
  default port 27017. No further configuration is needed. Verify
  with `mongosh --eval "db.runCommand({ping: 1})"` (expect `{ ok: 1 }`).
- **Linux (Ubuntu 24.04):** MongoDB 7.0 has no Ubuntu 24.04
  packages; use the official 8.0 repo:
  ```bash
  curl -fsSL https://www.mongodb.org/static/pgp/server-8.0.asc \
    | sudo gpg --dearmor -o /usr/share/keyrings/mongodb-server-8.0.gpg
  sudo chmod 644 /usr/share/keyrings/mongodb-server-8.0.gpg
  echo "deb [ arch=amd64,arm64 signed-by=/usr/share/keyrings/mongodb-server-8.0.gpg ] https://repo.mongodb.org/apt/ubuntu noble/mongodb-org/8.0 multiverse" \
    | sudo tee /etc/apt/sources.list.d/mongodb-org-8.0.list
  sudo apt-get update && sudo apt-get install -y mongodb-org
  bash scripts/start_mongo.sh
  ```
- If MongoDB is not reachable, the dashboard still runs and shows a
  clear "MongoDB not connected" status; sessions are not recorded.
- **VM-restart caveat (this dev VM only):** system files outside
  `$HOME` are wiped when this VM restarts, so the `mongod` binary
  can disappear after a reboot (the data in `data/mongodb/` survives).
  If `mongod: command not found` after a restart, reinstall from the
  cached packages and restart it:
  ```bash
  ls /var/cache/apt/archives/ | grep mongodb-org-server   # check what is cached
  sudo dpkg -i /var/cache/apt/archives/mongodb-org-server_8.0.38_amd64.deb \
             /var/cache/apt/archives/mongodb-mongosh_2.14.3_amd64.deb
  bash scripts/start_mongo.sh
  mongosh --eval "db.runCommand({ping: 1})"   # expect { ok: 1 }
  ```
  The app itself recovers without a restart once MongoDB is back
  (BUG-2 fix, 28 Nov 2026): a session started during the outage is
  logged retroactively. A durable fix (mongod binary under `$HOME`)
  is still open.

## Configuration

Edit `configs/config.yaml` (or copy it to `configs/config.local.yaml`
for machine-specific settings):

- `model.weights` — default `models/yolo11s_swarm_v4_best.pt`
  (YOLOv11-small, fine-tuned on the EO/IR dataset, v4, swapped 28 Nov 2026;
  v2 file kept on disk as `models/yolo11s_swarm_v2_best.pt`).
- `model.conf` — detection confidence threshold (also adjustable
  in the dashboard when starting a session).
- `video.source` — default video, `camera:0` for a local camera,
  or an RTSP/HTTP URL.
- `threat.defended_point`, `mother.threshold`, `cueing.every_s`
  — threat/mother/cueing behaviour.
- `dashboard.host`/`port` — default `127.0.0.1:5000`. Only change
  the host deliberately; the dashboard is localhost-only by default.
- `mongo.uri` / `mongo.db` — MongoDB connection.

## Dashboard

- **Live annotated video** — MJPEG stream with boxes, class labels,
  confidence, track IDs, threat rank and MOTHER flag.
- **Processing controls** — Start / Stop / Reset, source selection,
  confidence threshold, class display filter.
- **Status** — source, model, processing and MongoDB status, with
  readable errors.
- **Runtime metrics** — measured FPS, inference latency (mean/p95),
  frames processed, detections, max simultaneous tracks.
- **Mother drone panel** — live swarm-leader verdict ("Mother drone:
  Track 1 (confidence 0.57)" or "No mother drone" with the reason)
  plus the full calculation for every scored track: frames, eligible,
  follow, stability, centrality, area, conf and weighted total, with
  the mother row highlighted. Threshold 0.55. Scores are computed
  live from track behaviour (AD-03); no mother is ever invented.
- **Threat scoring panel** — live verdict ("Highest threat: Track 3
  (threat 0.58, priority 1, reaches the defended point in ~11.97 s)")
  plus the full AD-01 breakdown for every drone threat: priority,
  threat score, heading / speed / TTR component scores, time to
  reach and closing speed, with the priority-1 row highlighted.
  Weights 0.45 / 0.30 / 0.25. Only drone tracks are listed; birds
  and clutter are scored but are not threats and are never cued.
- **Active tracks** — live threat-ranked table with MOTHER flag.
- **Cueing panel** — the latest software-only cue as a readable
  table (cue ID, target track, threat score, priority, time to
  reach, heading, speed, mother flag, HUMAN_DECISION_REQUIRED,
  action NONE) plus the last 5 cues from cue history. A cue is a
  "look here" message only; it takes no action itself.
- **Health diagnostics** — CPU/memory/disk, Python/torch versions,
  compute device, model and MongoDB reachability.
- **Past sessions** — recorded sessions with annotated-video playback
  and JSON/CSV export.
- **Evaluation reports** — stored evaluation results with export.

## Screenshots

Dashboard during a live session on the tight-cluster test video
(`cluster_mother_test_v2.mp4`, v4 weights, 28 Nov 2026). The video
frame shows the mother drone boxed with the `MOTHER` label; the
Mother Drone panel shows the verdict and the full per-track score
table that produced it.

![Mother Drone panel with score table and MOTHER label on the video](docs/screenshots/mother-panel-live.png)

Full page (video, Mother Drone panel, threat table, cue panel, metrics):

![Full dashboard with Mother Drone panel](docs/screenshots/mother-panel-full.png)

Threat scoring + Cueing panels during a live session on the same
video (session `ee5d0d3563e646c0`, 28 Nov 2026): the Threat panel
shows the highest threat (track 3, 0.58, priority 1, TTR 11.97 s)
with the full per-track breakdown; the Cueing panel shows the
matching latest cue (95c5567a) and recent cue history.

![Threat scoring and Cueing panels with live values](docs/screenshots/threat-cueing-live.png)

![Full dashboard with Threat scoring and Cueing panels](docs/screenshots/threat-cueing-full.png)

## Demo video

Real-world run on unseen footage: a large quadcopter hovering close to the camera (Wikimedia Commons, "Quadcopter 20200202"), processed with the v4 weights. Best result of the 14-video unseen-data test (28 Nov 2026): drone detected in 123/123 frames (100%), 1 stable track ID, 0 bird and 0 clutter false alarms. 10.3 s, 123 frames, 1280x720.

[![Demo video — real quadcopter run, click to watch](docs/demo/real-quadcopter-demo-poster.jpg)](docs/demo/real-quadcopter-demo.mp4)

[Watch docs/demo/real-quadcopter-demo.mp4](docs/demo/real-quadcopter-demo.mp4) — click the poster above to open the video. (GitHub does not play mp4 files inside a README, so the poster above is a still frame from the video; on the file page use Download / View raw to watch it.)

The synthetic tight-cluster run is also in `docs/demo/cluster-mother-demo.mp4` — the mother drone (track 18 in that run) is boxed with a double red border and labelled `MOTHER`, with threat ranks and the cue stream.

## Offline processing and evaluation

```bash
# Process a video end to end (annotated mp4 + tracks.jsonl + summary.json)
.venv/bin/python scripts/run_offline.py --video data/raw/demo_eo.mp4 --out runs/demo_eo

# Evaluate against labelled ground truth (real precision/recall)
.venv/bin/python scripts/evaluate.py --video data/raw/demo_eo.mp4 \
  --gt data/annotations/demo_eo_gt.json --out runs/eval_eo --mongo
```

Evaluation metrics are always measured by running the model on the
labelled video: per-class precision/recall/F1, false positives,
false-alarm rate, inference latency, max simultaneous tracks, ID
switches, and bird/clutter confusion. See `reports/BUILD_REPORT.md`
for the measured numbers on the bundled demo videos.

Measured on demo_eo.mp4 frames 523-1122 (600 frames, 28 Nov 2026,
conf 0.35, IoU 0.5): drone P 0.9355 / R 0.8639 / F1 0.8983; bird
P 0.9796 / R 0.7973; clutter P 0.9875 / R 0.9083; 0 ID switches;
max 3 simultaneous drone tracks; latency mean 811 ms under CPU
contention. `data/raw/demo_eo_drones.mp4` is a 30 s excerpt of
demo_eo starting at 26 s, so drones are visible from frame 0.

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

## Troubleshooting

- **"model weights not found"** — check `model.weights` in
  `configs/config.yaml`; the file must exist under `models/`.
- **"video file not found"** — check `video.source`; demo videos
  live in `data/raw/`.
- **"MongoDB not connected"** — start MongoDB (see above); the
  dashboard keeps working, but sessions are not stored.
- **"could not open video source" (camera)** — no camera is
  attached at that index; use a recorded video instead.
- **Slow on CPU** — expected on a shared-CPU VM: this build measured
  ~800-1300 ms/frame (0.8-2 fps) while a training job used most of the
  CPU. On a quiet laptop CPU the same weights measured ~100 ms/frame
  in the EO/IR project. Lower `model.imgsz` to 416 in the config for
  speed, or run on a GPU machine.
- **Port 5000 busy** — `python run.py --port 5001`.

## Limitations (honest)

- Local CPU inference is slow: this build measured 0.8-2 fps at
  1280x720 on a shared-CPU VM while a training job used most of the
  CPU (see `reports/BUILD_REPORT.md`); the dashboard is a prototype,
  not a real-time edge deployment.
- The v4 model (default since 28 Nov 2026, mAP50 0.876 on data_v4/val
  vs v2 0.573) classifies real fixed-wing UAVs much better than v2
  (drone boxes 9,159 vs 4,427 on the real UAV video; bird confusion
  277 vs 661), but daylight close fixed-wing aircraft are still
  sometimes boxed as clutter and distant aerial ones as bird. Tight
  clusters still fragment tracks (112 track IDs for ~7 UAVs on the
  real video) and raise the false-alarm rate; see the evaluation
  report.
- Mother-drone identification is behaviour scoring, not a separate
  detector class; on videos with no real leader it correctly
  returns no mother.
- No Jetson/TensorRT deployment is included (no Jetson hardware
  was available); `models/` accepts an ONNX export via Ultralytics
  when needed. Edge steps are documented in the build report.
- Camera input is implemented and validated for error handling, but
  no camera hardware was attached to the build machine.
- **Unseen-data testing (28 Nov 2026): MIXED.** The v4 weights were
  tested on 14 real drone videos the model had never seen (Wikimedia
  Commons + Archive.org; no YouTube video could be downloaded from
  the build VM). Verdict: 4 GOOD, 6 OK, 4 POOR. Fixed-wing UAVs are
  now detected as drones (conf 0.82) and birds are not mistaken for
  drones, but night light-point drone shows are near-blind (0.2% of
  frames), small white clouds are boxed as drones, a cartoon end-card
  was boxed as a drone, and tracking fragments (23-61 IDs for one
  drone). Full report: `reports/UNSEEN_DATA_TEST_REPORT.md`. Do not
  treat this build as validated on unseen data until those failures
  are fixed and re-tested.

## Project layout

```
configs/        config.yaml (+ optional config.local.yaml)
data/           raw videos, annotations (ground truth), processed, mongodb
docs/           screenshots/ (dashboard), demo/ (annotated demo video)
models/         yolo11s_swarm_v4_best.pt (v4 weights, swapped 28 Nov 2026; v2 file kept on disk)
src/
  input/        video source (file / camera / stream)
  detection/    YOLO detector (detection + ByteTrack IDs)
  tracking/     track lifecycle bookkeeping
  visualization/ annotation (boxes, labels, threat, MOTHER)
  pipeline/     session runner (lifecycle, metrics, storage)
  evaluation/   offline evaluation (precision/recall/...)
  storage/      MongoDB store + CSV/JSON export
  dashboard/    Flask backend + plain HTML/CSS/JS frontend
  threat/       threat prioritisation (AD-01)
  cueing/       software-only cue interface (AD-02)
  mother/       mother-drone identification (AD-03)
  utils/        config loading, health diagnostics
tests/          pytest suite
scripts/        run_offline.py, evaluate.py, start_mongo.sh
runs/           session outputs, evaluation results
reports/        BUILD_REPORT.md
```
