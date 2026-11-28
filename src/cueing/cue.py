"""Cueing interface - software ONLY.

A cue tells an external counter-drone system "look here": target id,
class, position, priority and threat data. It is a message, not an
effector. There is no jamming, blocking, spoofing, takeover or weapon
code anywhere in this project, and no cue ever authorises an
engagement: every cue carries engagement="HUMAN_DECISION_REQUIRED"
and action="NONE".

Transports:
  * cue log  - one JSON file per cue + latest.json (always on)
  * REST     - GET /cue/latest and GET /cue/history (Flask, display app)
  * MQTT     - optional publish to a broker (off unless configured)
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Cue:
    cue_id: str
    timestamp: float
    target_track_id: int
    target_class: str
    priority: int            # 1 = highest
    threat: float
    x: float                 # normalised centre
    y: float
    w: float
    h: float
    heading_deg: float | None
    speed: float
    time_to_reach_s: float | None
    mother_flag: bool
    source: str = "drone-monitoring-ai"
    engagement: str = "HUMAN_DECISION_REQUIRED"
    action: str = "NONE - cue only, operator decides"

    def to_dict(self) -> dict:
        return {
            "cue_id": self.cue_id,
            "timestamp": self.timestamp,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.timestamp)),
            "target_track_id": self.target_track_id,
            "target_class": self.target_class,
            "priority": self.priority,
            "threat_score": self.threat,
            "position": {"x": self.x, "y": self.y, "w": self.w, "h": self.h},
            "heading_deg": self.heading_deg,
            "speed": self.speed,
            "time_to_reach_s": self.time_to_reach_s,
            "mother_drone": self.mother_flag,
            "source": self.source,
            "engagement": self.engagement,
            "action": self.action,
        }


class CuePublisher:
    """Writes cue files and (optionally) publishes to MQTT."""

    def __init__(self, out_dir: str | Path = "cues",
                 mqtt_broker: str | None = None, mqtt_topic: str = "c-uas/cue",
                 mqtt_port: int = 1883):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []
        self.mqtt_broker = mqtt_broker
        self.mqtt_topic = mqtt_topic
        self.mqtt_port = mqtt_port
        self._mqtt = None
        if mqtt_broker:
            try:
                import paho.mqtt.client as mqtt
                self._mqtt = mqtt.Client()
                self._mqtt.connect(mqtt_broker, mqtt_port, 60)
                self._mqtt.loop_start()
            except Exception as exc:  # broker unavailable: file log still works
                print(f"[cue] MQTT unavailable ({exc}); file log only")
                self._mqtt = None

    def publish(self, ranked: list[dict], mother_id: int | None,
                max_cues: int = 3) -> list[dict]:
        """Publish cues for the top-N drone threats. Returns cue dicts."""
        cues = []
        for item in ranked[:max_cues]:
            if not item.get("is_drone"):
                continue
            heading = None
            cue = Cue(
                cue_id=str(uuid.uuid4())[:8],
                timestamp=time.time(),
                target_track_id=item["track_id"],
                target_class="drone",
                priority=item["rank"],
                threat=item["threat"],
                x=item["x"], y=item["y"],
                w=item.get("w", 0.0), h=item.get("h", 0.0),
                heading_deg=heading,
                speed=item.get("speed", 0.0),
                time_to_reach_s=item.get("time_to_reach_s"),
                mother_flag=(mother_id == item["track_id"]),
            )
            d = cue.to_dict()
            cues.append(d)
            self.history.append(d)
            (self.out_dir / f"cue_{d['cue_id']}.json").write_text(
                json.dumps(d, indent=2))
            if self._mqtt is not None:
                try:
                    self._mqtt.publish(self.mqtt_topic, json.dumps(d))
                except Exception:
                    pass
        if cues:
            (self.out_dir / "latest.json").write_text(
                json.dumps(cues, indent=2))
        return cues

    def latest(self) -> list[dict]:
        return self.history[-3:] if self.history else []

    def close(self) -> None:
        if self._mqtt is not None:
            self._mqtt.loop_stop()
            self._mqtt.disconnect()
