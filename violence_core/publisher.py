"""1 Hz batch payload builder and MQTT-only publisher for violence-vision."""
from __future__ import annotations

import json
import time
from typing import Any

from .types import DetectionBox, ViolenceState


def build_payload(
    device_id: str,
    stream_id: str,
    frame_width: int,
    frame_height: int,
    detections: list[DetectionBox],
    alarm: ViolenceState,
    timestamp_ms: int | None = None,
    video_status: str = "ok",
) -> dict[str, Any]:
    """Build a contract-compliant `violence.alert/1` batch message.

    `video_status` is "ok", "lost" (no frames arrive) or "blank" (black or single-color picture).
    Unless it is "ok", `alarm.active == false` means unknown, not normal.
    """
    ts_ms = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
    valid = [d for d in detections if d.label in {"person", "fight"}]
    det_items = []
    for slot, d in enumerate(valid):
        cx_pct, cy_pct = d.center_pct(frame_width, frame_height)
        det_items.append(
            {
                "slot": slot,
                "label": d.label,
                "class_id": int(d.class_id),
                "confidence": round(float(d.confidence), 4),
                "cx_pct": cx_pct,
                "cy_pct": cy_pct,
                "bbox": {
                    "x": round(float(d.x1), 1),
                    "y": round(float(d.y1), 1),
                    "w": round(float(d.width), 1),
                    "h": round(float(d.height), 1),
                },
            }
        )

    return {
        "schema": "violence.alert/1",
        "device_id": device_id,
        "stream_id": stream_id,
        "timestamp": ts_ms,
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "video_status": video_status,
        "alarm": {
            "active": bool(alarm.active),
            "person_count": sum(1 for d in valid if d.label == "person"),
            "fight_count": sum(1 for d in valid if d.label == "fight"),
            "close_interaction": bool(alarm.close_interaction),
            "max_confidence": round(float(alarm.max_confidence), 4),
            "consecutive_hits": int(alarm.consecutive_hits),
        },
        "detections": det_items,
    }


class BatchPublisher:
    """Rate-limited 1 Hz MQTT/JSONL publisher."""

    def __init__(
        self,
        publish_hz: float = 1.0,
        mqtt_host: str | None = None,
        mqtt_port: int = 1883,
        topic_prefix: str = "vision/violence",
        client_id: str = "violence-vision",
    ) -> None:
        self.min_interval_s = 1.0 / max(0.1, publish_hz)
        self._last_pub_s = -1e9
        self.topic_prefix = topic_prefix.rstrip("/")
        self._mqtt = None
        if mqtt_host:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
            client.connect(mqtt_host, mqtt_port, keepalive=60)
            client.loop_start()
            self._mqtt = client

    def maybe_publish(self, payload: dict[str, Any], now_s: float, force: bool = False) -> bool:
        if now_s < self._last_pub_s:
            # Handle stream loop, source switch, or RTSP reconnect timestamp rewind.
            self._last_pub_s = -1e9
        if not force and (now_s - self._last_pub_s) < self.min_interval_s:
            return False
        self._last_pub_s = now_s
        if self._mqtt is not None:
            topic = f"{self.topic_prefix}/{payload['device_id']}/{payload['stream_id']}"
            self._mqtt.publish(topic, json.dumps(payload, ensure_ascii=False), qos=1)
        return True

    def close(self) -> None:
        if self._mqtt is not None:
            self._mqtt.loop_stop()
            self._mqtt.disconnect()
