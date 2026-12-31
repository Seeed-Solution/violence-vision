#!/usr/bin/env python3
"""Violence 2-stage showcase runner powered by `vision_base.showcase`."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VISION_BASE_PY = ROOT.parent / "retail-vision" / "core-py"
if VISION_BASE_PY.exists():
    sys.path.insert(0, str(VISION_BASE_PY))

import yaml

from backends.clip_preprocess import ClipFrameBuffer
from backends.rknn_common import detect_rk_soc
from backends.sources import iter_frames, redact_source_url, validate_rtsp_url
from violence_core import BatchPublisher, ViolenceAnalyzer, build_payload, has_close_interaction
from vision_base.showcase import OverlayBox, run_showcase

_MQTT_DISABLED_VALUES = {"none", "off", "disabled", "false"}


def _detect_rk_soc() -> str | None:
    soc = detect_rk_soc()
    return soc if soc in {"rk3576", "rk3588"} else None


def _resolve_model_path(raw: str | None, env_key: str, rknn_hint: str) -> str | None:
    override = os.environ.get(env_key, "").strip()
    if override:
        return override
    if not raw:
        return None
    p = Path(raw)
    soc = _detect_rk_soc()
    if p.suffix == ".rknn" and p.parent.is_dir():
        matches = sorted(m for m in p.parent.glob("*.rknn") if rknn_hint in m.name.lower())
        if soc:
            soc_matches = [m for m in matches if soc in m.name.lower()]
            if len(soc_matches) == 1 and (not p.exists() or soc not in p.name.lower()):
                return str(soc_matches[0])
        if not p.exists() and len(matches) == 1:
            return str(matches[0])
    if p.exists():
        return str(p)
    return raw


def _rtsp_state_path(state_path: Path | None = None) -> Path:
    if state_path is not None:
        return state_path
    env_path = os.environ.get("RTSP_STATE_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return ROOT / "data" / "rtsp_source.json"


def _load_persisted_rtsp(state_path: Path | None = None) -> str:
    path = _rtsp_state_path(state_path)
    if not path.is_file():
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return validate_rtsp_url(str(data.get("rtsp_url", "")))
    except Exception:
        return ""


def _save_persisted_rtsp(url: str, state_path: Path | None = None) -> None:
    cleaned = validate_rtsp_url(url)
    path = _rtsp_state_path(state_path)
    try:
        if not cleaned:
            if path.exists():
                path.unlink()
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rtsp_url": cleaned}, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except OSError as exc:
        print(f"[rtsp] warning: could not persist RTSP URL to {path}: {exc}", flush=True)


def _resolve_sources(cli_sources: list[str] | None, state_path: Path | None = None) -> dict[str, str]:
    if cli_sources:
        return dict(
            item.split("=", 1) if "=" in item else (f"cam-{i+1}", item)
            for i, item in enumerate(cli_sources)
        )
    sources: dict[str, str] = {}
    env_rtsp = os.environ.get("RTSP_URL", "").strip()
    if env_rtsp:
        sources["rtsp"] = validate_rtsp_url(env_rtsp)
    else:
        persisted_rtsp = _load_persisted_rtsp(state_path)
        if persisted_rtsp:
            sources["rtsp"] = persisted_rtsp

    samples_dir = ROOT / "samples"
    samples = sorted(samples_dir.glob("*.mp4")) if samples_dir.is_dir() else []
    for p in samples:
        sources[p.stem] = str(p)
    return sources


def build_mqtt_publisher(
    cfg: dict[str, Any],
    cli_mqtt: str | None = None,
    publisher_cls: type[BatchPublisher] = BatchPublisher,
) -> BatchPublisher | None:
    """Create a BatchPublisher from CLI/env/config MQTT settings."""
    mqtt_cfg = cfg.get("mqtt") or {}
    if cli_mqtt is not None:
        mqtt_host = cli_mqtt.strip()
    else:
        env_host = os.environ.get("MQTT_HOST", "").strip()
        mqtt_host = env_host or str(mqtt_cfg.get("host") or "").strip()

    if not mqtt_host or mqtt_host.lower() in _MQTT_DISABLED_VALUES:
        return None

    mqtt_port = int(os.environ.get("MQTT_PORT", "").strip() or mqtt_cfg.get("port", 1883))
    topic_prefix = (
        os.environ.get("MQTT_TOPIC_PREFIX", "").strip()
        or str(mqtt_cfg.get("topic_prefix") or "vision/violence")
    )
    device_id = str(cfg.get("device_id") or "edge")
    return publisher_cls(
        publish_hz=float(cfg.get("publish_hz", 1.0)),
        mqtt_host=mqtt_host,
        mqtt_port=mqtt_port,
        topic_prefix=topic_prefix,
        client_id=f"violence-{device_id}",
    )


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
    clip_path: str | None,
    core_mask: int | str | None = None,
):
    if not clip_path:
        return None
    p = Path(clip_path)
    exists = p.exists() or (backend_name == "tensorrt" and p.with_suffix(".onnx").exists())
    if not exists:
        return None
    if backend_name == "onnx":
        from backends.onnx_clip import OnnxClipClassifier

        return OnnxClipClassifier(clip_path)
    if backend_name == "rknn":
        from backends.rknn_clip import RknnClipClassifier

        return RknnClipClassifier(clip_path, core_mask=core_mask)
    if backend_name == "tensorrt":
        from backends.trt_clip import TrtClipClassifier

        return TrtClipClassifier(clip_path)
    return None


def _build_step_fn(cfg: dict[str, Any], detector: Any, clip_clf: Any, publisher: Any = None):
    """Create the per-frame processing callback with isolated per-stream ClipFrameBuffer."""
    anz_cfg = cfg.get("analyzer", {})
    clip_size = clip_clf.input_size if clip_clf is not None else 224
    state: dict[str, Any] = {
        "analyzer": None,
        "buf": ClipFrameBuffer(maxlen=8, size=clip_size),
        "mqtt_error_logged": False,
    }

    def step(frame_rgb, ts_s: float, reset: bool):
        if reset or state["analyzer"] is None:
            state["analyzer"] = ViolenceAnalyzer(
                window_size=int(anz_cfg.get("window_size", 10)),
                min_hits=int(anz_cfg.get("min_hits", 6)),
                min_fight_confidence=float(anz_cfg.get("min_fight_confidence", 0.40)),
                min_person_confidence=float(anz_cfg.get("min_person_confidence", 0.35)),
                max_dist_pct=float(anz_cfg.get("max_dist_pct", 35.0)),
                require_close_interaction=bool(anz_cfg.get("require_close_interaction", True)),
                cooldown_s=float(anz_cfg.get("cooldown_s", 5.0)),
            )
            state["buf"].clear()
        if clip_clf is not None:
            state["buf"].push(frame_rgb)
        dets = detector.detect(frame_rgb)
        if clip_clf is not None:
            # In 2-stage mode, drop noisy Stage-1 single-frame fight boxes so telemetry & overlay stay consistent.
            dets = [d for d in dets if d.label == "person"]
        h, w = frame_rgb.shape[:2]
        clip_prob = None
        if clip_clf is not None and state["buf"].ready:
            if has_close_interaction(dets, frame_width=w, max_dist_pct=state["analyzer"].max_dist_pct):
                ux1, uy1 = min(p.x1 for p in dets), min(p.y1 for p in dets)
                ux2, uy2 = max(p.x2 for p in dets), max(p.y2 for p in dets)
                clip_prob = clip_clf.predict_prob(state["buf"], crop_xyxy=(ux1, uy1, ux2, uy2))
        alarm = state["analyzer"].update(dets, frame_width=w, timestamp_s=ts_s, clip_fight_prob=clip_prob)
        payload = build_payload(cfg["device_id"], cfg["stream_id"], w, h, dets, alarm, int(time.time() * 1000))
        if publisher is not None:
            try:
                publisher.maybe_publish(payload, time.monotonic())
                state["mqtt_error_logged"] = False
            except Exception as exc:
                if not state["mqtt_error_logged"]:
                    print(f"[mqtt] publish error ({exc})", flush=True)
                    state["mqtt_error_logged"] = True
        boxes = [OverlayBox(d.label, d.confidence, d.x1, d.y1, d.x2, d.y2) for d in dets]
        extra = {
            "clip_prob": 0.0 if clip_prob is None else round(clip_prob, 4),
            "overlay_tag": None if clip_prob is None else f"8F Fight Prob: {clip_prob:.2f}",
        }
        return payload, boxes, extra

    return step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--clip-model", default=None)
    ap.add_argument("--source", action="append", default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--mqtt", default=None)
    ap.add_argument("--fps", type=float, default=5.0)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.board).read_text(encoding="utf-8"))
    if args.model:
        cfg["model_path"] = args.model
    if args.clip_model:
        cfg["clip_model_path"] = args.clip_model
    cfg["model_path"] = _resolve_model_path(cfg["model_path"], "MODEL_PATH", "yolo")
    cfg["clip_model_path"] = _resolve_model_path(cfg.get("clip_model_path"), "CLIP_MODEL_PATH", "clip")
    backend_name = args.backend or cfg["backend"]

    detector = _make_detector(backend_name, cfg)
    clip_clf = _make_clip_classifier(
        backend_name,
        cfg.get("clip_model_path"),
        core_mask=cfg.get("npu_core_mask"),
    )

    publisher = None
    try:
        publisher = build_mqtt_publisher(cfg, cli_mqtt=args.mqtt)
        if publisher is not None:
            print(f"[mqtt] enabled topic_prefix={publisher.topic_prefix}", flush=True)
    except Exception as exc:
        print(f"[mqtt] disabled ({exc})", flush=True)

    step = _build_step_fn(cfg, detector, clip_clf, publisher=publisher)

    sources = _resolve_sources(args.source)
    if sources:
        first_key = next(iter(sources))
        print(f"[source] active={first_key} target={redact_source_url(sources[first_key])}", flush=True)
    else:
        print("[source] no video source configured; waiting for RTSP URL via POST /api/rtsp", flush=True)
    manifest = json.loads((Path(__file__).parent / "manifest.json").read_text(encoding="utf-8"))
    run_showcase(
        manifest=manifest,
        sources=sources,
        frame_iter_fn=iter_frames,
        step_fn=step,
        backend_label=f"{backend_name.upper()} · 2-Stage",
        host=args.host,
        port=args.port,
        fps=args.fps,
        on_rtsp_update=_save_persisted_rtsp,
    )


if __name__ == "__main__":
    main()
