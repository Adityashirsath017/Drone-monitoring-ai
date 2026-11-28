"""Mother-drone (swarm leader) identification from video tracks.

Adapted from the RF/behaviour method in the sister project
~/workspace/drone-mother-detection (src/features.py). That method
scores each drone on signal strength, burst rate, position/speed
stability, centrality and a *follow score* (how much other drones'
velocity changes lag this drone's velocity changes).

In EO/IR video there is no RF signal, so the features are mapped to
video observables (mapping documented in the report):

  mean_rssi     -> mean box area (leader is usually larger / closer)
  burst rate    -> detection-confidence stability (leader tracked most
                   consistently)
  speed stability, heading stability, jitter -> from track kinematics
                   (smoothed speed, see below)
  centrality    -> mean distance to the SWARM centroid, computed
                   per frame from all tracks present in that frame.
                   Lower = more central. This is NOT the distance to
                   the track's own centroid: that old definition made
                   a long traversing mother look the least central
                   (its own spread is huge) and let short fragments
                   win. See fix notes, 27 Nov 2026.
  follow score  -> lag correlation of velocity changes between this
                   drone and every other drone, on smoothed
                   velocities and over lags 1..6 (best lag per pair),
                   so followers lagging 3-6 frames are counted. The
                   old lag-1-only score on raw per-frame diffs
                   collapsed to 0.0 for exactly that case, because
                   box-centre velocities are jittery frame to frame.

Follow score is an ABSOLUTE value (0..1), not min-max normalised:
min-max would force the best relative track to score 1.0 even when
no drone is actually followed by anyone, and a leaderless swarm
would then be flagged as having a mother.

Fragment / length guard (27 Nov 2026): a track is a mother
candidate only if it is long enough: length >= 40% of the longest
track AND length >= min(60, longest length) frames. Short
fragmented tracks are still scored and reported, but they can
never be selected as mother when a long track exists. The
``min(60, ...)`` term keeps the guard from excluding everything
on very short inputs (e.g. 20-frame unit-test tracks, where all
tracks are equally long); on a real video the 60-frame floor
applies. Each per-track score dict carries ``frames`` and
``eligible`` so callers can see why a high-scoring fragment lost.

Output: per-drone score 0..1 and the predicted mother track id when
the best ELIGIBLE score clears the threshold. A swarm with no
leader scores low for every drone and nothing is flagged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

THRESHOLD = 0.55
MIN_FRAMES = 60
MIN_FRACTION = 0.4
SMOOTH_WINDOW = 5
MAX_LAG = 6
W = {"area": 0.15, "conf": 0.10, "stability": 0.20,
     "centrality": 0.20, "follow": 0.35}


@dataclass
class VideoTrack:
    track_id: int
    xs: list = field(default_factory=list)      # centre x, normalised
    ys: list = field(default_factory=list)      # centre y, normalised
    areas: list = field(default_factory=list)   # w*h normalised
    confs: list = field(default_factory=list)
    vxs: list = field(default_factory=list)     # per-frame vx (norm units)
    vys: list = field(default_factory=list)
    frames: list = field(default_factory=list)  # absolute frame no. per sample;
    # empty = samples are consecutive from frame 0 (unit tests / old code)

    def add(self, x: float, y: float, w: float, h: float, conf: float,
            vx: float, vy: float, frame_no: int | None = None) -> None:
        self.xs.append(x)
        self.ys.append(y)
        self.areas.append(w * h)
        self.confs.append(conf)
        self.vxs.append(vx)
        self.vys.append(vy)
        self.frames.append(frame_no if frame_no is not None
                           else len(self.frames))


def _frames_of(t: VideoTrack) -> list[int]:
    if t.frames and len(t.frames) == len(t.xs):
        return list(t.frames)
    return list(range(len(t.xs)))


def _moving_average(values: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Centred moving average with shrinking windows at the edges."""
    n = len(values)
    if n == 0:
        return values
    half = window // 2
    csum = np.concatenate([[0.0], np.cumsum(values)])
    out = np.empty(n)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = (csum[hi] - csum[lo]) / (hi - lo)
    return out


def _smoothed_velocities(t: VideoTrack):
    """(frames, smoothed vx, smoothed vy) in frame order."""
    frames = np.array(_frames_of(t), dtype=int)
    order = np.argsort(frames, kind="stable")
    frames = frames[order]
    vx = np.array(t.vxs, dtype=float)[order]
    vy = np.array(t.vys, dtype=float)[order]
    return frames, _moving_average(vx), _moving_average(vy)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    return float(c) if np.isfinite(c) else 0.0


def _follow_score(me: VideoTrack, others: list[VideoTrack]) -> float:
    """How much other drones' velocity changes follow mine.

    Smoothed velocities, velocity changes (diff), aligned by absolute
    frame number, best lag in 1..MAX_LAG per (other, axis). Needs
    >= 8 paired samples per lag; otherwise that lag contributes 0.
    """
    if not others or len(me.vxs) < 4:
        return 0.0
    m_frames, m_vx, m_vy = _smoothed_velocities(me)
    if len(m_frames) < 4:
        return 0.0
    m_dvx = np.diff(m_vx)
    m_dvy = np.diff(m_vy)
    m_dframes = m_frames[1:]  # dv[i] is the change into frame m_frames[i+1]
    m_map_x = dict(zip(m_dframes.tolist(), m_dvx.tolist()))
    m_map_y = dict(zip(m_dframes.tolist(), m_dvy.tolist()))
    scores = []
    for o in others:
        if len(o.vxs) < 4:
            continue
        o_frames, o_vx, o_vy = _smoothed_velocities(o)
        if len(o_frames) < 4:
            continue
        o_dvx = np.diff(o_vx)
        o_dvy = np.diff(o_vy)
        o_dframes = o_frames[1:]
        o_map_x = dict(zip(o_dframes.tolist(), o_dvx.tolist()))
        o_map_y = dict(zip(o_dframes.tolist(), o_dvy.tolist()))
        for m_map, o_map in ((m_map_x, o_map_x), (m_map_y, o_map_y)):
            best = 0.0
            for lag in range(1, MAX_LAG + 1):
                common = [f for f in m_map if (f + lag) in o_map]
                if len(common) < 8:
                    continue
                a = np.array([m_map[f] for f in common])
                b = np.array([o_map[f + lag] for f in common])
                best = max(best, max(0.0, _pearson(a, b)))
            scores.append(best)
    return float(np.mean(scores)) if scores else 0.0


def _swarm_centrality(drones: list[VideoTrack]) -> dict[int, float]:
    """Mean per-frame distance to the swarm centroid (all tracks
    present in that frame). Frames with < 2 tracks are skipped:
    a lone track's distance to its own position is 0 and meaningless.
    Returns {track_id: mean distance}; tracks with no usable frame
    get the worst (largest) distance seen.
    """
    by_frame: dict[int, list[tuple[float, float]]] = {}
    for t in drones:
        for x, y, f in zip(t.xs, t.ys, _frames_of(t)):
            by_frame.setdefault(int(f), []).append((float(x), float(y)))
    centroid: dict[int, tuple[float, float]] = {}
    for f, pts in by_frame.items():
        if len(pts) < 2:
            continue
        centroid[f] = (float(np.mean([p[0] for p in pts])),
                       float(np.mean([p[1] for p in pts])))
    out: dict[int, float] = {}
    worst = 0.0
    for t in drones:
        dists = []
        for x, y, f in zip(t.xs, t.ys, _frames_of(t)):
            c = centroid.get(int(f))
            if c is not None:
                dists.append(math.hypot(float(x) - c[0], float(y) - c[1]))
        out[t.track_id] = float(np.mean(dists)) if dists else float("nan")
        if dists:
            worst = max(worst, out[t.track_id])
    for tid, v in out.items():
        if not np.isfinite(v):
            out[tid] = worst
    return out


def _norm(values: list[float]) -> list[float]:
    """Min-max normalise a list to 0..1 (all equal -> 0.5)."""
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def score_mother(tracks: list[VideoTrack], threshold: float = THRESHOLD) -> dict:
    """Score every drone track as a mother-drone candidate.

    Returns {"scores": {track_id: {...}}, "mother_id": int|None,
    "confidence": float}. Needs >= 2 tracks and >= 8 samples per track
    to say anything; otherwise mother_id is None. Only tracks
    passing the length guard (see module docstring) can be selected;
    their scores are reported with "eligible": False for the rest.
    """
    drones = [t for t in tracks if len(t.xs) >= 8]
    if len(drones) < 2:
        return {"scores": {}, "mother_id": None, "confidence": 0.0,
                "reason": "need >= 2 tracks with >= 8 samples"}
    max_len = max(len(t.xs) for t in drones)
    min_len = min(MIN_FRAMES, max_len)
    centrality = _swarm_centrality(drones)
    # raw features per track
    raw = {}
    for t in drones:
        _, svx, svy = _smoothed_velocities(t)
        speed = np.hypot(svx, svy)
        eligible = len(t.xs) >= MIN_FRACTION * max_len and len(t.xs) >= min_len
        raw[t.track_id] = {
            "area": float(np.mean(t.areas)),
            "conf": float(np.mean(t.confs)),
            "stability": float(1.0 / (1.0 + np.std(speed))),
            "centrality": centrality[t.track_id],  # lower = more central
            "follow": _follow_score(t, [o for o in drones if o is not t]),
            "frames": len(t.xs),
            "eligible": bool(eligible),
        }
    ids = list(raw.keys())
    eligible_ids = [i for i in ids if raw[i]["eligible"]]
    if not eligible_ids:
        eligible_ids = ids  # only for reporting; selection still refuses

    def _norm_from(values_eligible: list[float], value: float) -> float:
        """Normalise `value` against the ELIGIBLE tracks' range only,
        clipped to 0..1. Ineligible fragments must not set the scale:
        a perfectly constant fragment used to force the real leader's
        stability to 0.0 by min-max alone."""
        lo, hi = min(values_eligible), max(values_eligible)
        if hi - lo < 1e-9:
            return 0.5
        return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))

    area_n = {i: _norm_from([raw[j]["area"] for j in eligible_ids], raw[i]["area"]) for i in ids}
    conf_n = {i: _norm_from([raw[j]["conf"] for j in eligible_ids], raw[i]["conf"]) for i in ids}
    stab_n = {i: _norm_from([raw[j]["stability"] for j in eligible_ids], raw[i]["stability"]) for i in ids}
    cent_n = {i: 1.0 - _norm_from([raw[j]["centrality"] for j in eligible_ids], raw[i]["centrality"]) for i in ids}
    scores: dict[int, dict] = {}
    for i in ids:
        # follow is absolute (0..1), not min-max normalised: see docstring
        foll_n = float(np.clip(raw[i]["follow"], 0.0, 1.0))
        total = (W["area"] * area_n[i] + W["conf"] * conf_n[i]
                 + W["stability"] * stab_n[i] + W["centrality"] * cent_n[i]
                 + W["follow"] * foll_n)
        scores[i] = {
            "mother_score": round(float(total), 4),
            "area": round(area_n[i], 3), "conf": round(conf_n[i], 3),
            "stability": round(stab_n[i], 3),
            "centrality": round(cent_n[i], 3),
            "follow": round(foll_n, 3),
            "frames": raw[i]["frames"],
            "eligible": raw[i]["eligible"],
        }
    eligible_ids = [i for i in ids if raw[i]["eligible"]]
    if not eligible_ids:
        return {"scores": scores, "mother_id": None, "confidence": 0.0,
                "threshold": threshold,
                "reason": "no track passes the length guard"}
    best_id = max(eligible_ids, key=lambda k: scores[k]["mother_score"])
    best = scores[best_id]["mother_score"]
    return {"scores": scores,
            "mother_id": best_id if best >= threshold else None,
            "confidence": round(float(best), 4),
            "threshold": threshold}
