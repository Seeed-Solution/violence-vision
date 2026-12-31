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

from backends.clip_preprocess import ClipFrameBuffer
from backends.sources import iter_frames
from violence_core import BatchPublisher, ViolenceAnalyzer, build_payload, has_close_interaction


def _make_detector(backend_name: str, cfg: dict):
    model_path = cfg["model_path"]
    input_size = int(cfg.get("input_size", 640))
    conf = float(cfg.get("conf_threshold", 0.35))
    nms = float(cfg.get("nms_threshold", 0.45))

    if backend_name == "onnx":
        from backends.onnx_yolo import OnnxYoloDetector

        return OnnxYoloDetector(model_path, input_size=input_size, conf_threshold=conf, nms_threshold=nms)
    if backend_name == "rknn":
        from backends.rknn_yolo import RknnYoloDetector

        return RknnYoloDetector(
            model_path,
            input_size=input_size,
            conf_threshold=conf,
            nms_threshold=nms,
            core_mask=cfg.get("npu_core_mask"),
        )
    if backend_name == "tensorrt":
        from backends.trt_yolo import TrtYoloDetector

        return TrtYoloDetector(model_path, input_size=input_size, conf_threshold=conf, nms_threshold=nms)
    raise ValueError(f"Unsupported backend: {backend_name}")


def _make_clip_classifier(
    backend_name: str,
    clip_model_path: str | None,
    core_mask: int | str | None = None,
):
    if not clip_model_path or not os.path.exists(clip_model_path):
        return None
    if backend_name == "onnx":
        from backends.onnx_clip import OnnxClipClassifier

        return OnnxClipClassifier(clip_model_path)
    if backend_name == "rknn":
        from backends.rknn_clip import RknnClipClassifier

        return RknnClipClassifier(clip_model_path, core_mask=core_mask)
    if backend_name == "tensorrt":
        from backends.trt_clip import TrtClipClassifier

        return TrtClipClassifier(clip_model_path)
    return None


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

    detector = _make_detector(backend_name, cfg)
    clip_clf = _make_clip_classifier(
        backend_name,
        cfg.get("clip_model_path"),
        core_mask=cfg.get("npu_core_mask"),
    )
    anz_cfg = cfg.get("analyzer", {})
    analyzer = ViolenceAnalyzer(
        window_size=int(anz_cfg.get("window_size", 10)),
        min_hits=int(anz_cfg.get("min_hits", 6)),
        min_fight_confidence=float(anz_cfg.get("min_fight_confidence", 0.40)),
        min_person_confidence=float(anz_cfg.get("min_person_confidence", 0.35)),
        max_dist_pct=float(anz_cfg.get("max_dist_pct", 18.0)),
        require_close_interaction=bool(anz_cfg.get("require_close_interaction", True)),
        cooldown_s=float(anz_cfg.get("cooldown_s", 5.0)),
    )
    mqtt_cfg = cfg.get("mqtt", {})
    mqtt_host = args.mqtt or os.environ.get("MQTT_HOST", "").strip() or None
    publisher = BatchPublisher(
        publish_hz=float(cfg.get("publish_hz", 1.0)),
        mqtt_host=mqtt_host,
        mqtt_port=int(mqtt_cfg.get("port", 1883)),
        topic_prefix=mqtt_cfg.get("topic_prefix", "vision/violence"),
        client_id=f"violence-{cfg['device_id']}",
    )

    frame_buf = ClipFrameBuffer(maxlen=8, size=clip_clf.input_size if clip_clf is not None else 224)
    os.makedirs(args.out, exist_ok=True)
    jsonl_path = os.path.join(args.out, "payloads.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as out_f:
        for frame_rgb, ts_s in iter_frames(args.source):
            h, w = frame_rgb.shape[:2]
            if clip_clf is not None:
                frame_buf.push(frame_rgb)
            dets = detector.detect(frame_rgb)
            clip_prob = None
            if clip_clf is not None and frame_buf.ready:
                persons = [d for d in dets if d.label == "person"]
                if has_close_interaction(persons, frame_width=w, max_dist_pct=analyzer.max_dist_pct):
                    ux1 = min(p.x1 for p in persons)
                    uy1 = min(p.y1 for p in persons)
                    ux2 = max(p.x2 for p in persons)
                    uy2 = max(p.y2 for p in persons)
                    clip_prob = clip_clf.predict_prob(frame_buf, crop_xyxy=(ux1, uy1, ux2, uy2))
            alarm = analyzer.update(dets, frame_width=w, timestamp_s=ts_s, clip_fight_prob=clip_prob)
            payload = build_payload(
                device_id=cfg["device_id"],
                stream_id=cfg["stream_id"],
                frame_width=w,
                frame_height=h,
                detections=dets,
                alarm=alarm,
                timestamp_ms=int(ts_s * 1000),
            )
            if publisher.maybe_publish(payload, ts_s):
                out_f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    publisher.close()
    if hasattr(detector, "close"):
        detector.close()
    if clip_clf is not None and hasattr(clip_clf, "close"):
        clip_clf.close()


if __name__ == "__main__":
    main()
