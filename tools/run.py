#!/usr/bin/env python3
"""Run violence-vision pipeline on video / image directory / RTSP stream."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from backends.pipeline import DEFAULT_INTERVAL_S, ViolencePipeline, make_clip_classifier, make_detector
from backends.sources import iter_file_samples, iter_samples
from violence_core import BatchPublisher


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True, help="Path to board config.yaml")
    ap.add_argument("--source", required=True, help="Video file, image dir, or RTSP URL")
    ap.add_argument("--backend", default=None, help="Override backend (onnx|rknn|tensorrt)")
    ap.add_argument("--model", default=None, help="Override model path")
    ap.add_argument("--clip-model", default=None, help="Override 8-frame clip classifier path")
    ap.add_argument("--out", default="out", help="Output directory for payloads.jsonl")
    ap.add_argument("--mqtt", default=None, help="Override MQTT broker host")
    args = ap.parse_args()

    with open(args.board, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.model:
        cfg["model_path"] = args.model
    if args.clip_model:
        cfg["clip_model_path"] = args.clip_model
    backend_name = args.backend or cfg["backend"]

    detector = make_detector(backend_name, cfg)
    clip_clf = make_clip_classifier(backend_name, cfg.get("clip_model_path"), core_mask=cfg.get("npu_core_mask"))
    pipeline = ViolencePipeline(cfg, detector, clip_clf)
    interval_s = clip_clf.spec.interval_s if clip_clf is not None else DEFAULT_INTERVAL_S
    mqtt_cfg = cfg.get("mqtt", {})
    mqtt_host = args.mqtt or os.environ.get("MQTT_HOST", "").strip() or None
    publisher = BatchPublisher(
        publish_hz=float(cfg.get("publish_hz", 1.0)),
        mqtt_host=mqtt_host,
        mqtt_port=int(mqtt_cfg.get("port", 1883)),
        topic_prefix=mqtt_cfg.get("topic_prefix", "vision/violence"),
        client_id=f"violence-{cfg['device_id']}",
    )

    live = args.source.lower().startswith(("rtsp://", "rtsps://"))
    samples = iter_samples(args.source, interval_s) if live else iter_file_samples(args.source, interval_s)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "payloads.jsonl"), "w", encoding="utf-8") as out_f:
        for frame_rgb, ts_s, behind in samples:
            result = pipeline.process(frame_rgb, ts_s, behind)
            if result is None:
                continue
            payload = result[0]
            if not live:
                payload["timestamp"] = int(ts_s * 1000)
            if publisher.maybe_publish(payload, ts_s):
                out_f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    publisher.close()
    if hasattr(detector, "close"):
        detector.close()
    if clip_clf is not None and hasattr(clip_clf, "close"):
        clip_clf.close()


if __name__ == "__main__":
    main()
