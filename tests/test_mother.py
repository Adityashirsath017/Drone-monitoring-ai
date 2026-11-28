"""Unit tests for the fixed mother-drone scoring (27 Nov 2026).

(a) leader changes velocity, followers lag 4 frames -> leader wins.
(b) a short fragment track must not beat a long leader track.
(c) a swarm with no leader / no follow correlation -> mother_id None.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mother.mother import VideoTrack, score_mother


def _leader_follower(n=120, lag=4):
    """Leader velocity steps at t=40 and t=80; followers copy it lag
    frames later. Positions integrate the velocities, so stored vx
    and positions agree. Leader is bigger / steadier / central."""
    leader = VideoTrack(1)
    followers = [VideoTrack(2), VideoTrack(3)]
    lx, ly = 0.8, 0.4
    fpos = [(0.85, 0.45), (0.85, 0.35)]

    def lvx(t):
        return 0.10 if t < 40 else (-0.10 if t < 80 else 0.05)

    def lvy(t):
        return 0.0 if t < 40 else (0.08 if t < 80 else -0.06)

    for t in range(n):
        vx, vy = lvx(t), lvy(t)
        lx += vx * 0.002
        ly += vy * 0.002
        leader.add(lx, ly, 0.06, 0.04, 0.92, vx, vy)
        for k, f in enumerate(followers):
            fv_x = lvx(t - lag) if t - lag >= 0 else lvx(0)
            fv_y = lvy(t - lag) if t - lag >= 0 else lvy(0)
            x, y = fpos[k]
            x += fv_x * 0.002
            y += fv_y * 0.002
            fpos[k] = (x, y)
            f.add(x, y, 0.04, 0.025, 0.85, fv_x, fv_y)
    return leader, followers


def test_leader_with_4_frame_lag_wins():
    leader, followers = _leader_follower()
    res = score_mother([leader, *followers])
    assert res["mother_id"] == 1, res
    assert res["confidence"] >= 0.55, res
    assert res["scores"][1]["follow"] > 0.5, res["scores"][1]


def test_short_fragment_cannot_beat_long_leader():
    leader, followers = _leader_follower(n=200)
    # fragment: 20 frames only, perfect-looking features, copies leader
    frag = VideoTrack(99)
    for t in range(20):
        frag.add(0.8, 0.4, 0.07, 0.05, 0.99, 0.10, 0.0)
    res = score_mother([leader, *followers, frag])
    assert res["scores"][99]["eligible"] is False, res["scores"][99]
    assert res["mother_id"] == 1, res


def test_no_leader_returns_none():
    rng = random.Random(7)
    tracks = []
    for tid in range(1, 4):
        tr = VideoTrack(tid)
        x, y = 0.5 + (tid - 2) * 0.06, 0.4
        for t in range(120):
            vx = rng.uniform(-0.1, 0.1)
            vy = rng.uniform(-0.1, 0.1)
            x += vx * 0.002
            y += vy * 0.002
            tr.add(x, y, 0.04, 0.025, 0.85, vx, vy)
        tracks.append(tr)
    res = score_mother(tracks)
    assert res["mother_id"] is None, res
    assert res["confidence"] < 0.55, res
