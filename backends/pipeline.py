"""The per-sample pipeline used by the web server, the CLI and the evaluation tools."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

from violence_core import DetectionBox, ViolenceAnalyzer, ViolenceState, build_payload, has_close_interaction
from violence_core.model_spec import load_spec_for, spec_path_for

from .clip_preprocess import ClipBuffer

# Interval between frames when no clip model, and therefore no model settings, is configured.
DEFAULT_INTERVAL_S = 0.2


def make_detector(backend_name: str, cfg: dict[str, Any]):
    model_path = cfg["model_path"]
    common = {
        "input_size": int(cfg.get("input_size", 640)),
        "conf_threshold": float(cfg.get("conf_threshold", 0.35)),
        "nms_threshold": float(cfg.get("nms_threshold", 0.45)),
    }
    if backend_name == "onnx":
        from .onnx_yolo import OnnxYoloDetector

        return OnnxYoloDetector(model_path, **common)
    if backend_name == "rknn":
        from .rknn_yolo import RknnYoloDetector

        return RknnYoloDetector(model_path, **common, core_mask=cfg.get("npu_core_mask"))
    if backend_name == "tensorrt":
        from .trt_yolo import TrtYoloDetector

        return TrtYoloDetector(model_path, **common)
    raise ValueError(f"Unsupported backend: {backend_name}")


def make_clip_classifier(backend_name: str, clip_path: str | None, core_mask: int | str | None = None):
    """Load the clip model after its settings file, and run it once on an empty clip.

    A missing model, a bad settings file, or settings that do not fit the model stop the start.
    """
    if not clip_path:
        return None
    p = Path(clip_path)
    if not (p.exists() or (backend_name == "tensorrt" and p.with_suffix(".onnx").exists())):
        raise FileNotFoundError(f"clip model {clip_path} is missing")
    spec = load_spec_for(clip_path)
    print(f"[clip] model={p.name} {spec}", flush=True)
    if backend_name == "onnx":
        from .onnx_clip import OnnxClipClassifier

        clf = OnnxClipClassifier(clip_path, spec)
    elif backend_name == "rknn":
        from .rknn_clip import RknnClipClassifier

        clf = RknnClipClassifier(clip_path, spec, core_mask=core_mask)
    elif backend_name == "tensorrt":
        from .trt_clip import TrtClipClassifier

        clf = TrtClipClassifier(clip_path, spec)
    else:
        raise ValueError(f"Unsupported backend: {backend_name}")

    try:
        prob = clf.predict_prob(np.zeros((spec.frames, spec.size, spec.size, 3), np.uint8))
    except Exception as exc:
        raise RuntimeError(f"{clip_path} does not accept the input described in {spec_path_for(clip_path)}: {exc}") from exc
    if not np.isfinite(prob):
        raise RuntimeError(f"{clip_path} returned {prob} for an empty clip")
    return clf


def make_analyzer(cfg: dict[str, Any], spec=None) -> ViolenceAnalyzer:
    """Scene settings come from the board config, decision settings from the model."""
    scene = dict(cfg.get("analyzer") or {})
    if spec is not None:
        ignored = sorted(spec.decision.keys() & scene.keys())
        if ignored:
            print(f"[config] analyzer.{', analyzer.'.join(ignored)} ignored: set by the clip model file", flush=True)
    owned = spec.decision if spec is not None else {}
    gate = "require_close_interaction"
    source = "clip model file" if gate in owned else "board config" if gate in scene else "default"
    analyzer = ViolenceAnalyzer(**{**scene, **owned})
    print(f"[config] {gate}={str(analyzer.require_close_interaction).lower()} (from {source})", flush=True)
    return analyzer


def is_blank(frame_rgb: np.ndarray) -> bool:
    """True for a black or single-color picture: covered lens, dead sensor, signal-loss screen.

    Percentiles ignore a date or camera name drawn on top; a dark but visible scene has more range.
    """
    low, high = np.percentile(frame_rgb[::8, ::8].mean(axis=2), (5, 95))
    return bool(high - low < 6)


class ViolencePipeline:
    """Feed samples in order; one instance per stream."""

    def __init__(self, cfg: dict[str, Any], detector: Any, clip_clf: Any = None) -> None:
        self.cfg = cfg
        self.detector = detector
        self.clip_clf = clip_clf
        spec = clip_clf.spec if clip_clf is not None else None
        self.buffer = ClipBuffer(spec) if spec is not None else None
        self.analyzer = make_analyzer(cfg, spec)
        self._last_close_s = float("-inf")
        self._frame_size = (0, 0)

    def reset(self) -> None:
        self.analyzer.reset()
        self._last_close_s = float("-inf")
        if self.buffer is not None:
            self.buffer.clear()

    def process(self, frame_rgb: np.ndarray | None, ts_s: float, behind: bool = False):
        """Return `(payload, detections, clip_prob)`, or None for a frame that only fills the clip.

        `behind` means a newer sample is waiting: inference is skipped so the output stays
        current, while the clip still gets every sample at the interval the model expects.
        """
        if frame_rgb is None or is_blank(frame_rgb):
            self.reset()
            return self._payload([], ViolenceState(), "lost" if frame_rgb is None else "blank"), [], None

        if self.buffer is not None:
            self.buffer.push(frame_rgb, ts_s)
        if behind:
            return None
        h, w = frame_rgb.shape[:2]
        self._frame_size = (w, h)
        dets = self.detector.detect(frame_rgb)
        if self.clip_clf is None:
            return self._payload(dets, self.analyzer.update(dets, w, ts_s)), dets, None

        # Stage-1 single-frame fight boxes are noise once the clip model decides.
        dets = [d for d in dets if d.label == "person"]
        if has_close_interaction(self.analyzer.persons(dets), w, self.analyzer.max_dist_pct):
            self._last_close_s = ts_s
        clip_prob = None
        # Fighters often merge into one box, so closeness anywhere in the clip opens the gate.
        if self.buffer.ready and (
            not self.analyzer.require_close_interaction or self._last_close_s >= self.buffer.start_s
        ):
            clip_prob = self.clip_clf.predict_prob(self.buffer.clip())
        state = self.analyzer.update(dets, w, ts_s, clip_fight_prob=clip_prob or 0.0)
        return self._payload(dets, state), dets, clip_prob

    def _payload(self, dets: list[DetectionBox], state: ViolenceState, video_status: str = "ok") -> dict[str, Any]:
        return build_payload(
            self.cfg["device_id"],
            self.cfg["stream_id"],
            *self._frame_size,
            dets,
            state,
            int(time.time() * 1000),
            video_status=video_status,
        )
