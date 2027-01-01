"""Clip model input, shared by training, evaluation and every deployment backend.

There is exactly one path from a video to a model input:
sampled frame -> `prepare_frame` -> stack of `spec.frames` -> `clip_to_nchw_f32` / `clip_to_nhwc_u8`.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from violence_core.model_spec import ClipModelSpec

from .sources import iter_file_samples

_LETTERBOX_PAD = 114


def prepare_frame(frame_rgb: np.ndarray, spec: ClipModelSpec) -> np.ndarray:
    """Scale the whole frame to `(size, size, 3)` uint8 RGB with plain bilinear sampling."""
    if not isinstance(frame_rgb, np.ndarray) or frame_rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 HxWx3 RGB numpy.ndarray")
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
        raise ValueError(f"Expected non-empty HxWx3 RGB frame, got shape {frame_rgb.shape}")
    size = spec.size
    if spec.resize == "stretch":
        return cv2.resize(frame_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    h, w = frame_rgb.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), _LETTERBOX_PAD, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(
        frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR
    )
    return canvas


def sample_video(path: str, spec: ClipModelSpec) -> np.ndarray:
    """All prepared frames of a video, `spec.interval_s` apart: `(N, S, S, 3)` uint8 RGB.

    Any `spec.frames` consecutive entries are one model input, as in deployment.
    """
    frames = [prepare_frame(s.frame_rgb, spec) for s in iter_file_samples(path, spec.interval_s)]
    return np.stack(frames) if frames else np.empty((0, spec.size, spec.size, 3), np.uint8)


def _check_clip(clip: np.ndarray, spec: ClipModelSpec) -> None:
    expected = (spec.frames, spec.size, spec.size, 3)
    if clip.shape != expected or clip.dtype != np.uint8:
        raise ValueError(f"Expected uint8 clip {expected}, got {clip.dtype} {clip.shape}")


def clip_to_nchw_f32(clip: np.ndarray, spec: ClipModelSpec) -> np.ndarray:
    """`(T, S, S, 3)` uint8 -> normalized `(1, T*3, S, S)` float32, channels F0RGB..F7RGB."""
    _check_clip(clip, spec)
    normalized = (clip.astype(np.float32) - np.float32(spec.mean)) / np.float32(spec.std)
    return np.ascontiguousarray(normalized.transpose(0, 3, 1, 2).reshape(1, -1, spec.size, spec.size))


def clip_to_nhwc_u8(clip: np.ndarray, spec: ClipModelSpec) -> np.ndarray:
    """`(T, S, S, 3)` uint8 -> `(1, S, S, T*3)` uint8; RKNN models carry mean/std inside."""
    _check_clip(clip, spec)
    return np.ascontiguousarray(clip.transpose(1, 2, 0, 3).reshape(1, spec.size, spec.size, -1))


class ClipBuffer:
    """The last `spec.frames` prepared frames; starts over when the stream skipped or rewound."""

    def __init__(self, spec: ClipModelSpec) -> None:
        self.spec = spec
        self._frames: deque[np.ndarray] = deque(maxlen=spec.frames)
        self._times: deque[float] = deque(maxlen=spec.frames)

    def push(self, frame_rgb: np.ndarray, ts_s: float) -> None:
        prepared = prepare_frame(frame_rgb, self.spec)
        if self._times and not 0 < ts_s - self._times[-1] <= 2.5 * self.spec.interval_s:
            self.clear()
        self._frames.append(prepared)
        self._times.append(ts_s)

    def clear(self) -> None:
        self._frames.clear()
        self._times.clear()

    @property
    def ready(self) -> bool:
        return len(self._frames) == self.spec.frames

    @property
    def start_s(self) -> float:
        return self._times[0]

    def clip(self) -> np.ndarray:
        return np.stack(self._frames)


def softmax_fight_prob(logits: np.ndarray) -> float:
    """Convert `[1, 2]` logits `[non_fight, fight]` to fight probability in `[0, 1]`."""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.size != 2:
        raise ValueError(f"Expected two logits [non_fight, fight], got shape {np.shape(logits)}")
    e = np.exp(arr - arr.max())
    return float(e[1] / e.sum())
