"""Threat prioritisation for tracked drone swarm members.

Each track is scored on the three factors the requirement names:

  1. heading  - is the drone flying TOWARD the defended point?
  2. speed    - how fast is it closing?
  3. time-to-reach (TTR) - how soon could it arrive?

Scores are combined with documented weights. Nothing here decides
an engagement: the ranked list is shown to the operator and sent as
a cue; the engagement decision stays with the human operator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# weights (documented in the report)
W_HEADING = 0.45
W_SPEED = 0.30
W_TTR = 0.25

# reference values (configurable via config.yaml)
DEFENDED_POINT = (0.5, 0.85)   # normalised image coords: centre-bottom
MAX_SPEED_PX_S = 400.0         # px/s at 1280x720, 20 fps
TTR_HORIZON_S = 30.0           # beyond this, TTR contributes ~0


@dataclass
class TrackState:
    track_id: int
    cls: int
    x: float          # centre x, normalised 0-1
    y: float          # centre y, normalised 0-1
    w: float
    h: float
    vx: float = 0.0   # px/s in image coords (normalised units * fps)
    vy: float = 0.0
    speed: float = 0.0
    conf: float = 0.0
    age_frames: int = 0
    history: list = field(default_factory=list)


def _heading_score(state: TrackState, defended: tuple[float, float]) -> float:
    """cos(angle between velocity and direction to defended point), 0..1."""
    if state.speed < 1e-6:
        return 0.0
    dx = defended[0] - state.x
    dy = defended[1] - state.y
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return 1.0
    cosang = (state.vx * dx + state.vy * dy) / (state.speed * dist)
    return float(max(0.0, min(1.0, (cosang + 1.0) / 2.0)))


def _speed_score(state: TrackState) -> float:
    return float(max(0.0, min(1.0, state.speed / MAX_SPEED_PX_S)))


def _ttr(state: TrackState, defended: tuple[float, float]) -> float:
    """Time-to-reach in seconds, inf if not closing."""
    dx = defended[0] - state.x
    dy = defended[1] - state.y
    dist = math.hypot(dx, dy)
    closing = (state.vx * dx + state.vy * dy) / dist if dist > 1e-6 else 0.0
    if closing <= 1e-6:
        return math.inf
    return float(dist / closing)


def score_track(state: TrackState,
                defended: tuple[float, float] = DEFENDED_POINT) -> dict:
    """Return the threat breakdown for one track."""
    hs = _heading_score(state, defended)
    ss = _speed_score(state)
    ttr = _ttr(state, defended)
    ts = 0.0 if math.isinf(ttr) else float(max(0.0, 1.0 - ttr / TTR_HORIZON_S))
    total = W_HEADING * hs + W_SPEED * ss + W_TTR * ts
    return {
        "track_id": state.track_id,
        "cls": state.cls,
        "threat": round(total, 4),
        "heading_score": round(hs, 4),
        "speed_score": round(ss, 4),
        "ttr_score": round(ts, 4),
        "time_to_reach_s": None if math.isinf(ttr) else round(ttr, 2),
        "speed": round(state.speed, 2),
        "x": round(state.x, 4),
        "y": round(state.y, 4),
        "w": round(state.w, 4),
        "h": round(state.h, 4),
    }


def rank_tracks(states: list[TrackState],
                defended: tuple[float, float] = DEFENDED_POINT) -> list[dict]:
    """Rank drone tracks by threat, highest first. Birds/clutter included
    in the input are scored but flagged non-threat (they are not drones)."""
    scored = [score_track(s, defended) for s in states]
    for s in scored:
        s["is_drone"] = (s["cls"] == 0)
    scored.sort(key=lambda d: (d["is_drone"], d["threat"]), reverse=True)
    for i, s in enumerate(scored):
        s["rank"] = i + 1
    return scored
