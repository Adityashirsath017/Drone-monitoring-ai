# Unseen-data test of the v4 drone-detection model (YOLOv11s)

**Date:** 28 Nov 2026
**Model:** `models/yolo11s_swarm_v4_colab/weights/best.pt` (YOLOv11s, 3 epochs on data_v4, val mAP50 0.876)
**Pipeline:** `src/pipeline/run.py` (YOLO detection + ByteTrack + threat scoring + mother-drone module), confidence threshold **0.35** (same as all other v4 evals)
**Purpose:** Aditya's gate before GitHub — test v4 on at least 10 different videos it never saw, and report honestly whether it is good on unseen data.

## Method

- **Videos:** 14 real videos, all unseen (none of them, and no frame from them, is in data_v2 or data_v4 training/validation). Sources: Wikimedia Commons (12) and Archive.org (2). No YouTube video could be downloaded from this VM (see "YouTube" note below) — the test set is the 14 videos already on disk, per Aditya's instruction of 28 Nov 2026 17:55 IST.
- **Pre-processing:** every video trimmed to its first 90 s (or its full length if shorter) and re-encoded to max 1280 px wide at 25 fps. Because the VM's CPU is heavily shared, U07–U09 and U12–U14 were run at 6 fps / first 60 s to finish in reasonable time (see per-video "eval fps" column). Detection is per-frame, so the fps change does not alter the detection verdict; it only makes tracking/mother numbers less continuous, and this is stated per video.
- **Counts:** boxes per class (drone/bird/clutter) counted from the pipeline's `tracks.jsonl`; frames-with-detections %, max simultaneous drone tracks, unique drone track IDs (fragmentation), mother result — all read off the real pipeline output, nothing invented.
- **No ground truth** exists for these videos, so **no precision/recall is claimed**. Instead each video was visually verified on 2–3 annotated sample frames (saved in `frames/`): visible drones missed? non-drones boxed as drone? birds called drone? Each video gets an honest verdict (good / ok / poor) with the specific reason. Where visible drones could be counted in sampled frames, detected-vs-visible is reported as an approximate recall with the counting method stated.

## Results — per-video table

| # | Video (source) | Content | Eval | Frames | Frames w/ det. | Drone boxes | Bird | Clutter | Max simul. drones | Unique drone IDs | Mother | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U01 | Quadcopter, football field (Commons) | Mixed FPV + ground view, 1 quad | 12 fps, 65 s | 777 | 25.6% | 199 | 0 | 0 | 1 | 23 | null (0.325) | **OK** |
| U02 | Quadcopter close-up, park (Commons) | Big quad hovering near camera | 12 fps, 10 s | 123 | 100% | 123 | 0 | 0 | 1 | 1 | null (0.0) | **GOOD** |
| U03 | Valdosta drone show pt 1 (Commons) | Night light show, ~100 light-point drones | 12 fps, 90 s | 1080 | 0.2% | 2 | 0 | 0 | 1 | 2 | null (0.0) | **POOR** |
| U04 | Valdosta drone show pt 2 (Commons) | Night light show, star/bell formations | 12 fps, 90 s | 1080 | 21.3% | 229 | 1 | 0 | 1 | 3 | null (0.325) | **POOR** |
| U05 | BLM drone training (Commons) | Quad on landing pad + flight, day | 12 fps, 39 s | 466 | 73.2% | 341 | 0 | 0 | 1 | 61 | null (0.325) | **OK** |
| U06 | BLM orchard (Commons) | Mostly FPV (no drone in frame); ground shots | 12 fps, 23 s | 275 | 26.5% | 106 | 0 | 0 | 3 | 5 | null (0.409) | **POOR** |
| U07 | Arbaeen quadcopter (Commons) | Military quad in hazy mountain sky | 6 fps, 60 s | 360 | 65.0% | 234 | 0 | 0 | 1 | 12 | null (0.325) | **GOOD** |
| U08 | Bird-drone interaction (Commons) | Hundreds of birds, NO drone in frame | 6 fps, 60 s | 360 | 4.7% | 17 | 0 | 0 | 1 | 5 | null (0.0) | **GOOD** |
| U09 | Vanuatu documentary (Commons) | Mixed aerial + ground, drone only in parts | 6 fps, 60 s | 360 | 38.3% | 138 | 0 | 0 | 1 | 12 | null | **OK** |
| U10 | Eagles vs Drones (Commons) | Eagles + quadcopters, documentary | 12 fps, 90 s | 1080 | 28.1% | 290 | 13 | 0 | 1 | 16 | null (0.325) | **OK** |
| U11 | Drone Racing (Commons) | TV segment: interviews + FPV + tabletop quads | 12 fps, 90 s | 1080 | 40.2% | 482 | 0 | 0 | 3 | 25 | null (0.4668) | **OK** |
| U12 | Romanian counter-drone (Commons) | Military fixed-wing UAV + helicopter + troops | 6 fps, 60 s | 360 | 73.9% | 219 | 0 | 74 | 2 | 10 | null (0.325) | **GOOD** |
| U13 | Swan Voyager VTOL (Archive.org) | Fixed-wing VTOL test flight, mostly self-view FPV | 6 fps, 60 s | 360 | 12.5% | 45 | 0 | 0 | 1 | 2 | null (0.0) | **POOR** |
| U14 | CH-5 UAV (Archive.org) | Large fixed-wing MALE UAV, airshow + display | 6 fps, 60 s | 360 | 77.2% | 278 | 0 | 9 | 2 | 6 | null (0.4859) | **OK** |

## Per-video notes (visually verified)

### U01 — OK
Quadcopter over a football field; the video mixes FPV shots (no drone in frame) with ground shots (one quad visible). The model detects the quad in the ground segments (199 boxes, 1 per detection frame) and correctly produces nothing on the FPV/title frames. Two problems: (1) **detection flicker** — frame 388 shows a large, clear black quadcopter dead-centre with NO box, after the same drone was tracked (track 80) in frames 381–384; the model drops an easy, close, slow target for stretches of frames. (2) **Fragmentation** — 23 track IDs for what is essentially one drone across several shots (partly scene cuts, partly re-init after flicker). No false alarms (0 bird, 0 clutter).

### U02 — GOOD
Large quadcopter hovering close to the camera, park/city background. Detected in **123/123 frames, one stable track (ID 1), tight box, conf 0.78**, threat label correct. This is the model at its best: a near, clear, slow quadcopter in daylight. No false alarms.

### U03 — POOR
Night drone light show: ~100 drones visible as bright light points forming a flag pattern in a dark sky. The model detected **2 boxes in 1080 frames (0.2%)**. Annotated frame 540 shows ~100 light points and zero boxes. The drones have no visible airframe — only light points — and the model, trained on daytime EO/IR airframe images, does not recognise them at all.

### U04 — POOR (and misleadingly "better" than U03)
Same night show, part 2. 21.3% of frames have a drone box (229 boxes) — but the boxes are **wrong**: frame 540 shows ONE giant box (`drone #9 0.53`) drawn around the whole star-shaped formation of ~70 light points, treating the entire swarm as a single drone. Frame 270 (a bell formation) has no box at all. So the model cannot resolve individual light-point drones; at best it occasionally boxes a whole bright cluster as one big drone. The 21% number must not be read as "21% of drones detected" — it is one box per formation, per frame.

### U05 — OK
BLM drone training, day. Quadcopter on a landing pad between two operators, correctly boxed (`drone #42 0.75`, tight box) and tracked through its flight segments (341 boxes, 73.2% of frames; the other ~27% are title cards / shots with no drone, correctly empty). Fragmentation is high — **61 track IDs** for one drone across several shots (scene cuts plus re-init). Mother flag flickered (track 26 at 0.55 in one frame) and the final state is null (0.325); with a single drone there is no real mother to find, so null is the honest answer.

### U06 — POOR (false alarms)
Mostly FPV footage (drone's own camera looking down at fields — no drone in frame, correctly empty in frames 137/206). The problem is the ground segments: frame 68 has **three false "drone" boxes and no real drone** — two small white **clouds** in the sky (conf 0.38, 0.49) and a **dirt mound / tarp** on the ground (conf 0.42). All 106 "drone" boxes in this video are of this kind: the model fires on small white clouds and bright ground clutter. The "max 3 simultaneous drones" is three false boxes in one frame. Small white clouds are a real false-alarm weakness.

### U07 — GOOD
Military quadcopter flying in a hazy sky over mountains. The drone is small and distant (~40 px) — and the model catches it reliably: frames 90 and 180 both show a tight box (`drone #10 0.69`, `drone #11 0.60`) with correct threat labels. 65% of frames have a detection (234 boxes); the rest are ground close-ups / shots with no drone in the air. This is the best distant/small-drone result in the set: a small quad in haze is detected at conf 0.60–0.69. 12 track IDs for one drone across shots (some fragmentation, some scene cuts).

### U08 — GOOD (bird false-alarm test)
Hundreds of real birds covering a sandbar, shot from the air; NO drone in frame. The model produced only **17 "drone" boxes in 360 frames (4.7%)**, in 3 short bursts (frames 149–165, 258–263, 281) — each burst is one track briefly locking onto a single bird/speck in the water. The flock as a whole is never called drones, and the sampled frames (90, 180) show thousands of birds with zero boxes. The model also never labels any bird as "bird" (0 bird boxes) — the birds here are a few pixels each, too small for the bird class — but for the question that matters (does it mistake birds for drones?), it passes: 17 isolated false boxes across 360 frames of thousands of birds.

### U09 — OK
Vanuatu emergency-response documentary. Much of the first 60 s is storm/aftermath and interview footage with no drone (frame 180: correctly empty). Where the drone appears — a white DJI Phantom on a dirt road with its operators — it is boxed tightly and correctly (`drone #6 0.72`, frame 90). 138 drone boxes in 38.3% of frames; the rest is non-drone documentary footage. 12 track IDs for the Phantom across shots. No false alarms.

### U10 — OK
Documentary about eagles vs drones: a mix of outdoor drone/eagle footage and long indoor/interview stretches (a person carrying an eagle up a stairwell, close-ups of eagle feathers) with no drone in frame — correctly empty in frames 270/540. The model produced 290 drone boxes in the outdoor segments and **13 bird boxes** (birds labelled as bird, not drone — the discrimination works here). No bird was called a drone, no clutter boxes. The 28.1% detection rate reflects the documentary format (most frames have no drone), not a detection failure. Fragmentation moderate (16 IDs).

### U11 — OK
A TV news segment about drone racing: interviews (frames 270/540, correctly empty), FPV racing footage (frame 810, correctly empty — the camera drone's own view), and ground/tabletop shots of racing quads. In the tabletop shot (frame 997) three quads are boxed: two correctly (`#97 0.79` tight, `#98 0.75`), but `#99 0.48` is one giant box merging two separate red-prop quads (plus a tiny white quad) into a single "drone". Track #97 is also wrongly flagged MOTHER (threat 0.57) — these quads are sitting still on a table, not flying in a swarm. 482 drone boxes in 40.2% of frames; 25 IDs across shots (fragmentation). No bird/clutter confusion.

### U12 — GOOD
Romanian counter-drone training footage. The key result: a **fixed-wing military UAV in flight is detected as a drone at conf 0.82 with a tight box** (frame 270) — the v4 fixed-wing training works on real footage, unlike v2 which called fixed-wing aircraft clutter/bird. A large military helicopter on the ground is correctly labelled **clutter** (`clutter #5 0.68`, frame 90), not drone — the 74 clutter boxes are mostly this helicopter, correctly classified. Soldier/truck shots are correctly empty (frame 180). 219 drone boxes in 73.9% of frames, only 10 track IDs, max 2 simultaneous.

### U13 — POOR
Swan Voyager VTOL test flight. The video is mostly **self-view FPV** (the camera is on the VTOL looking down at a town — frames 90/180, correctly empty), so the VTOL itself is rarely visible from outside. But the counts are misleading: **all 45 "drone" boxes are false alarms**. 44 of them (frames 248–291) are the video's end-card — an anime-style illustration of two women ("Naomi Wu / SexyCyborg") boxed as `drone #4 0.52`. The one other box (frame 16) is a rooftop feature/palm tree at conf ~0.4. The VTOL in flight was never detected. The end-card false alarm is a real weakness: the model boxes a cartoon drawing as a drone at 0.52 for 44 consecutive frames.

### U14 — OK
CH-5 medium-altitude long-endurance UAV, a news segment with airshow/display footage. The CH-5 is detected as a drone in 77.2% of frames (278 boxes, only 6 track IDs — the most stable tracking in the set). Frame 270 shows the CH-5 on display boxed correctly (`drone #5 0.56`). The weakness is box quality: when two aircraft are in frame, the model merges them into one oversized box (frame 180: the foreground stealth UAV and the background CH-5 become a single `drone #2 0.45`; frame 90 similarly includes a second aircraft). Correct class, loose/merged boxes. 9 clutter boxes (ground equipment). No bird confusion.

## Overall verdict

**MIXED — good on its home turf, not good enough yet as a general unseen-data detector.**

- **Where it works:**
  - Near/medium, clear, slow quadcopters in daylight against sky or ground (U02 perfect, 123/123 frames; U01/U05/U07/U09 detect the drone in its visible segments).
  - **Fixed-wing UAVs are now detected as drones** — the v4 fix works on real footage: the Romanian fixed-wing UAV at conf 0.82 with a tight box (U12) and the CH-5 in 77.2% of frames (U14). v2 called fixed-wing aircraft clutter/bird; v4 does not.
  - **Bird discrimination works:** in the two bird videos, no bird was systematically called a drone. U08 (hundreds of birds, no drone): only 17 isolated false drone-boxes in 360 frames. U10 (eagles + drones): 13 bird boxes, all labelled bird, zero bird-as-drone. A helicopter is correctly labelled clutter (U12, 74 clutter boxes).
  - No hallucinated drones on empty FPV frames (U01/U06 aerial segments, U13 self-view footage are correctly empty).
- **Where it fails:**
  1. **Night light-point swarms:** essentially blind (U03 0.2%, U04 only whole-formation boxes). A drone show — the canonical multi-drone night scenario — is not detected as individual drones.
  2. **False alarms on sky clutter:** small white clouds and bright ground objects get boxed as "drone" at conf 0.38–0.49 (U06). Same failure mode as the tight-cluster FAR in the earlier evaluation.
  3. **False alarm on non-aircraft imagery:** the model boxes a cartoon/anime illustration as a drone at 0.52 for 44 consecutive frames (U13 end-card), and a rooftop feature at ~0.4. Anything drone-shaped-ish in a flat image can trigger it.
  4. **Detection flicker + fragmentation:** it drops a large, clear, slow quadcopter for stretches of frames (U01 frame 388), and tracking fragments heavily (23–61 IDs for one drone across shots; U05 61 IDs).
  5. **Merged/loose boxes:** when two aircraft are close together, the model merges them into one giant box (U11 tabletop `#99 0.48`, U14 `#2 0.45`), and flags a false MOTHER on stationary tabletop drones (U11).

**Gate recommendation: DO NOT publish to GitHub as "good on unseen data" yet.** The daytime quadcopter and fixed-wing cases pass, and bird discrimination works — those are real wins over v2. But the night-swarm blindness and the cloud/cartoon false alarms are exactly the scenarios the system is built for (swarm detection, EO/IR). Fix first, then re-test on the same videos.

## Failure pattern and what would fix it

1. **Night / light-point drones:** no training data of this regime (drones as bare light points in darkness). Fix: add night drone-show / light-point examples (real footage or labelled synthetic light-point swarms) to the training set, and/or a dedicated "light cluster" pre-detector. The IR training data does not cover this — the drones here are visible-light points, not thermal blobs.
2. **Cloud false alarms:** the clutter class does not cover small white clouds against blue sky. Fix: add hard-negative cloud/sky images (with clutter labels) and raise the effective threshold for tiny sky detections; consider a minimum box-size / context rule for sky regions.
3. **Cartoon / flat-image false alarms:** the model fires on drone-shaped drawings and rooftop features. Fix: add hard-negative images of drone-like drawings, posters, and ground clutter (labelled clutter), so the model learns shape-alone is not enough.
4. **Flicker + fragmentation:** detection confidence dips below 0.35 on easy targets for stretches of frames, and ByteTrack re-inits a new ID each time. Fix: lower the track-keep threshold / longer track buffer so a brief detection gap does not kill the track; and/or temporal smoothing of detections (a drone seen in frame N−1 and N+1 should be kept in frame N).
5. **Merged boxes on close aircraft:** NMS / box regression merges two nearby aircraft into one box. Fix: more training examples of two nearby drones as separate boxes (the tight-cluster data helps here), and check NMS IoU threshold for this case.

## YouTube — why these 14 videos, and the stuck URLs

Aditya asked for minimum 10 YouTube videos. Every route tried from this VM failed:
- **yt-dlp (all clients — web, tv, android, ios):** YouTube returns "Sign in to confirm you're not a bot" / SABR-only (no downloadable formats). One video downloaded once, then the bot check blocked everything.
- **Piped API** (pipedapi.kavin.rocks, reallyaweso.me, drgns.space, us.projectsegfau.lt): all unreachable from this VM (connection failed / 502).
- **Invidious API** (yewtu.be 403; inv.us.projectsegfau.lt, iv.datura.network, invidious.privacyredirect.com unreachable).
- **Cobalt API** (`api.cobalt.tools`): reachable but now requires a JWT API key (registration with email — not done, per the no-accounts rule); `co.api.video` unreachable.
- **Other downloaders:** loader.to needs an API key (registration); 9xbuddy needs JS execution (interactive challenge); ytmp3.cc API returns 410 Gone; y2mate/y2meta unreachable; savefrom is JS-driven.

Per Aditya's follow-up ("do NOT stall on it, note the video's URL and keep going"), the test proceeded with the 14 videos already downloaded (Commons + Archive.org), which meet the 10-video minimum and the variety requirements. The YouTube URLs that could NOT be downloaded from this VM are:

- Guinness drone swarm: https://www.youtube.com/watch?v=LpaSXwpKzGk
- Sunset drone: https://www.youtube.com/watch?v=ID0sVndpWDM
- Fixed-wing flight test: https://www.youtube.com/watch?v=m2O8MBCbXy0
- MQ-9 Reaper: https://www.youtube.com/watch?v=ufb46NAjW-Y
- Eagle vs DJI Mini 2: https://www.youtube.com/watch?v=aFUTMhxmO_o
- Eagle takedown: https://www.youtube.com/watch?v=Hr-xBtVU4lg
- Quad ground-to-sky: https://www.youtube.com/watch?v=XnZ0PXfw0A0
- Drone 5000 ft: https://www.youtube.com/watch?v=0-5j0uYxlLI
- Thermal night drone: https://www.youtube.com/watch?v=v0c-R9qjUCw
- Bionic bird-like drones: https://www.youtube.com/watch?v=8x-6Ee_DRKk
- FPV racing nationals: https://www.youtube.com/watch?v=fGlBLBwvFRo
- NYC drone show: https://www.youtube.com/watch?v=8OVxooFHIPw

These can be downloaded through the browser (Aditya's device) and tested later; they were NOT used here and no result is claimed for them.

## Coverage gaps (honest)

- **No thermal/IR video** in the test set: no IR video source was reachable, and the on-disk RGBT IR sequences were already used in training (every 15th frame), so they are not unseen. IR performance on unseen data is therefore untested here.
- **No true dusk footage:** the low-light coverage is the two night drone-show videos only.
- **Fixed-wing:** covered by U12 (Romanian fixed-wing UAV, GOOD) and U14 (CH-5, OK); U13 (Swan VTOL) was mostly self-view FPV and the VTOL was never detected in flight — a weak fixed-wing test, not a clean pass.
- **Birds:** covered by U08 (bird flock, no drone — GOOD, only 17 isolated false boxes) and U10 (eagles + drones — OK, 13 bird boxes, no bird called a drone).
- **Eval fps note:** U01–U06, U10 and U11 were run at 12 fps (first 90 s); U07–U09 and U12–U14 at 6 fps (first 60 s), because the shared VM CPU is heavily contended (inference 400 ms–3 s/frame during this run, vs ~166 ms/frame when the VM is idle). Latency/fps numbers in the counts files are contention-inflated and are not the model's real speed — do not quote them as model latency.

## Files

- This report: `~/workspace/your_files/drone-swarm-eoir-unseen-test/unseen-test-report.md`
- Annotated sample frames: `~/workspace/your_files/drone-swarm-eoir-unseen-test/frames/` (3 per video)
- Per-video counts: `~/workspace/drone-swarm-eoir/unseen_test/results/<id>_counts.json`
- Raw pipeline outputs: `~/workspace/drone-swarm-eoir/unseen_test/runs/<id>/` (annotated.mp4, tracks.jsonl, summary.json)
- Video list + sources: `~/workspace/drone-swarm-eoir/unseen_test/manifest.json`
