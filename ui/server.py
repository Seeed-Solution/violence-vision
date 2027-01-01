#!/usr/bin/env python3
"""Violence 2-stage showcase runner powered by `sensecraft_showcase`."""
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

import yaml

from backends.pipeline import DEFAULT_INTERVAL_S, ViolencePipeline, make_clip_classifier, make_detector
from backends.rknn_common import detect_rk_soc
from backends.sources import iter_samples, redact_source_url, validate_rtsp_url
from violence_core import BatchPublisher
from sensecraft_showcase import OverlayBox, run_showcase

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


def _build_step_fn(pipeline: ViolencePipeline, publisher: Any = None):
    """Wrap the pipeline for the showcase engine: reset on source change, publish, draw."""
    mqtt_error_logged = False

    def step(frame_rgb, ts_s: float, reset: bool, behind: bool = False):
        nonlocal mqtt_error_logged
        if reset:
            pipeline.reset()
        result = pipeline.process(frame_rgb, ts_s, behind)
        if result is None:
            return None
        payload, dets, clip_prob = result
        if publisher is not None:
            try:
                publisher.maybe_publish(payload, time.monotonic())
                mqtt_error_logged = False
            except Exception as exc:
                if not mqtt_error_logged:
                    print(f"[mqtt] publish error ({exc})", flush=True)
                    mqtt_error_logged = True
        boxes = [OverlayBox(d.label, d.confidence, d.x1, d.y1, d.x2, d.y2) for d in dets]
        extra = {
            "clip_prob": 0.0 if clip_prob is None else round(clip_prob, 4),
            "overlay_tag": None if clip_prob is None else f"Fight Prob: {clip_prob:.2f}",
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
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.board).read_text(encoding="utf-8"))
    if args.model:
        cfg["model_path"] = args.model
    if args.clip_model:
        cfg["clip_model_path"] = args.clip_model
    cfg["model_path"] = _resolve_model_path(cfg["model_path"], "MODEL_PATH", "yolo")
    cfg["clip_model_path"] = _resolve_model_path(cfg.get("clip_model_path"), "CLIP_MODEL_PATH", "clip")
    backend_name = args.backend or cfg["backend"]

    # Clip model first: its settings are checked before the detector loads or builds an engine.
    clip_clf = make_clip_classifier(
        backend_name,
        cfg.get("clip_model_path"),
        core_mask=cfg.get("npu_core_mask"),
    )
    detector = make_detector(backend_name, cfg)

    publisher = None
    try:
        publisher = build_mqtt_publisher(cfg, cli_mqtt=args.mqtt)
        if publisher is not None:
            print(f"[mqtt] enabled topic_prefix={publisher.topic_prefix}", flush=True)
    except Exception as exc:
        print(f"[mqtt] disabled ({exc})", flush=True)

    step = _build_step_fn(ViolencePipeline(cfg, detector, clip_clf), publisher=publisher)
    interval_s = clip_clf.spec.interval_s if clip_clf is not None else DEFAULT_INTERVAL_S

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
        frame_iter_fn=lambda source: iter_samples(source, interval_s),
        step_fn=step,
        backend_label=f"{backend_name.upper()} · 2-Stage",
        host=args.host,
        port=args.port,
        on_rtsp_update=_save_persisted_rtsp,
    )


if __name__ == "__main__":
    main()
