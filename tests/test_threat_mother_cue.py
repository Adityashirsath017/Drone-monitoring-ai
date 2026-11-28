"""Unit tests for threat scoring, mother scoring and cueing (AD-01..AD-03).

Adapted from the proven tests of the EO/IR reference project.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cueing.cue import CuePublisher
from src.mother.mother import VideoTrack, score_mother
from src.threat.prioritise import TrackState, rank_tracks, score_track


def test_threat_heading_toward_defended_is_high():
    s = TrackState(track_id=1, cls=0, x=0.5, y=0.2, w=0.05, h=0.03,
                   vx=0.0, vy=0.3, speed=0.3)
    r = score_track(s, defended=(0.5, 0.85))
    assert r["heading_score"] > 0.9, r
    assert r["threat"] > 0.4, r


def test_threat_heading_away_is_low():
    s = TrackState(track_id=1, cls=0, x=0.5, y=0.2, w=0.05, h=0.03,
                   vx=0.0, vy=-0.3, speed=0.3)
    r = score_track(s, defended=(0.5, 0.85))
    assert r["heading_score"] < 0.1, r
    assert r["time_to_reach_s"] is None, r


def test_threat_ranking_orders_by_threat():
    fast = TrackState(track_id=1, cls=0, x=0.5, y=0.3, w=0.05, h=0.03,
                      vx=0.0, vy=0.35, speed=0.35)
    slow = TrackState(track_id=2, cls=0, x=0.5, y=0.3, w=0.05, h=0.03,
                      vx=0.0, vy=0.05, speed=0.05)
    ranked = rank_tracks([slow, fast])
    assert ranked[0]["track_id"] == 1
    assert ranked[0]["rank"] == 1


def test_threat_bird_is_not_a_drone_threat():
    bird = TrackState(track_id=5, cls=1, x=0.5, y=0.3, w=0.05, h=0.03,
                      vx=0.0, vy=0.35, speed=0.35)
    ranked = rank_tracks([bird])
    assert ranked[0]["is_drone"] is False


def test_mother_follow_score_picks_leader():
    leader = VideoTrack(1)
    f1, f2 = VideoTrack(2), VideoTrack(3)
    for t in range(20):
        lvx = 0.10 if t < 10 else -0.10
        leader.add(0.5 + t * 0.001, 0.3, 0.05, 0.03, 0.9, lvx, 0.0)
        fvx = 0.10 if t < 11 else -0.10
        f1.add(0.5 + t * 0.001 - 0.05, 0.32, 0.04, 0.02, 0.85, fvx, 0.0)
        f2.add(0.5 + t * 0.001 + 0.05, 0.28, 0.04, 0.02, 0.85, fvx, 0.0)
    res = score_mother([leader, f1, f2], threshold=0.0)
    assert res["mother_id"] == 1, res


def test_mother_needs_two_tracks():
    one = VideoTrack(1)
    for t in range(10):
        one.add(0.5, 0.3, 0.05, 0.03, 0.9, 0.1, 0.0)
    res = score_mother([one])
    assert res["mother_id"] is None


def test_cue_is_software_only(tmp_path):
    pub = CuePublisher(tmp_path)
    ranked = [{"track_id": 7, "cls": 0, "is_drone": True, "rank": 1,
               "threat": 0.8, "x": 0.5, "y": 0.3, "w": 0.05, "h": 0.03,
               "speed": 120.0, "time_to_reach_s": 12.5}]
    cues = pub.publish(ranked, mother_id=7)
    assert len(cues) == 1
    c = cues[0]
    assert c["engagement"] == "HUMAN_DECISION_REQUIRED"
    assert "NONE" in c["action"]
    assert c["mother_drone"] is True
    assert c["source"] == "drone-monitoring-ai"
    assert (tmp_path / "latest.json").exists()
    pub.close()


def test_cue_skips_non_drones(tmp_path):
    pub = CuePublisher(tmp_path)
    ranked = [{"track_id": 3, "cls": 1, "is_drone": False, "rank": 1,
               "threat": 0.9, "x": 0.5, "y": 0.3, "w": 0.05, "h": 0.03,
               "speed": 50.0, "time_to_reach_s": 5.0}]
    assert pub.publish(ranked, mother_id=None) == []
    pub.close()
