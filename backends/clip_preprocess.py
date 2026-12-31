"""Fast anti-aliased preprocessing for 8-frame stacked 2D temporal violence classifier."""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - exercised when opencv is not installed
    cv2 = None  # type: ignore[assignment]


def _validate_rgb_frame(frame: np.ndarray) -> None:
    """Validate that `frame` is a non-empty HxWx3 uint8 RGB ndarray."""
    if not isinstance(frame, np.ndarray):
        raise ValueError(f"Expected uint8 HxWx3 RGB numpy.ndarray, got {type(frame).__name__}")
    if frame.ndim != 3 or frame.shape[0] <= 0 or frame.shape[1] <= 0 or frame.shape[2] != 3:
        raise ValueError(f"Expected non-empty HxWx3 RGB frame, got shape {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB frame, got dtype {frame.dtype}")


def _compute_crop_bounds(
    orig_h: int,
    orig_w: int,
    crop_xyxy: tuple[float, float, float, float] | None,
) -> tuple[int, int, int, int] | None:
    """Compute ±15% padded crop clamped to frame bounds; return None if too small (<=16px)."""
    if crop_xyxy is None:
        return None
    x1, y1, x2, y2 = crop_xyxy
    pw = (x2 - x1) * 0.15
    ph = (y2 - y1) * 0.15
    cx1 = max(0, int(round(x1 - pw)))
    cy1 = max(0, int(round(y1 - ph)))
    cx2 = min(orig_w, int(round(x2 + pw)))
    cy2 = min(orig_h, int(round(y2 + ph)))
    if cx2 > cx1 + 16 and cy2 > cy1 + 16:
        return cx1, cy1, cx2, cy2
    return None


def _crop_frame_rgb(
    frame: np.ndarray,
    crop_xyxy: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Apply ±15% padded crop clamped to frame bounds; fall back to full frame if too small."""
    h, w = frame.shape[:2]
    bounds = _compute_crop_bounds(h, w, crop_xyxy)
    if bounds is None:
        return frame
    cx1, cy1, cx2, cy2 = bounds
    return frame[cy1:cy2, cx1:cx2]


def _select_buffered_roi(
    orig_frame: np.ndarray,
    half_frame: np.ndarray | None,
    orig_h: int,
    orig_w: int,
    crop_xyxy: tuple[float, float, float, float] | None,
    target_size: int,
) -> np.ndarray:
    """Select full-res or cached half-res ROI adaptively without losing small-target detail."""
    bounds = _compute_crop_bounds(orig_h, orig_w, crop_xyxy)
    if bounds is None:
        if half_frame is not None and orig_h >= target_size * 2 and orig_w >= target_size * 2:
            return half_frame
        return orig_frame

    cx1, cy1, cx2, cy2 = bounds
    crop_w = cx2 - cx1
    crop_h = cy2 - cy1
    # Small/medium targets crop directly from full-resolution frame to preserve all detail.
    if crop_w < target_size * 2 or crop_h < target_size * 2 or half_frame is None:
        return orig_frame[cy1:cy2, cx1:cx2]

    buf_h, buf_w = half_frame.shape[:2]
    sx = buf_w / float(orig_w)
    sy = buf_h / float(orig_h)
    bx1 = max(0, min(buf_w, int(round(cx1 * sx))))
    by1 = max(0, min(buf_h, int(round(cy1 * sy))))
    bx2 = max(0, min(buf_w, int(round(cx2 * sx))))
    by2 = max(0, min(buf_h, int(round(cy2 * sy))))
    if bx2 - bx1 >= 2 and by2 - by1 >= 2:
        return half_frame[by1:by2, bx1:bx2]
    return orig_frame[cy1:cy2, cx1:cx2]


def _resize_rgb_fast(frame: np.ndarray, size: int) -> np.ndarray:
    """Anti-aliased fast RGB resize to `(size, size, 3)` uint8 without mutating `frame`."""
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if cv2 is not None:
        cur = frame
        while cur.shape[0] >= size * 2 and cur.shape[1] >= size * 2:
            cur = cv2.pyrDown(cur)
        if cur.shape[0] != size or cur.shape[1] != size:
            cur = cv2.resize(cur, (size, size), interpolation=cv2.INTER_LINEAR)
        if cur.dtype != np.uint8:
            cur = np.asarray(cur, dtype=np.uint8)
        return cur
    from PIL import Image

    return np.asarray(
        Image.fromarray(frame).resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def stack_clip_frames(
    frames_rgb: Sequence[np.ndarray],
    size: int = 224,
    crop_xyxy: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Resize/crop 8 RGB frames to C-contiguous `(1, 24, size, size)` float32 in `[0.0, 1.0]`."""
    if len(frames_rgb) != 8:
        raise ValueError(f"Expected 8 frames, got {len(frames_rgb)}")
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    out = np.empty((1, 24, size, size), dtype=np.float32)
    scale = np.float32(255.0)
    for i, frame in enumerate(frames_rgb):
        _validate_rgb_frame(frame)
        resized = _resize_rgb_fast(_crop_frame_rgb(frame, crop_xyxy), size)
        np.divide(np.transpose(resized, (2, 0, 1)), scale, out=out[0, i * 3 : (i + 1) * 3])
    return out


def stack_clip_frames_nhwc_u8(
    frames_rgb: Sequence[np.ndarray],
    size: int = 224,
    crop_xyxy: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Resize/crop 8 RGB frames to C-contiguous `(1, size, size, 24)` uint8."""
    if len(frames_rgb) != 8:
        raise ValueError(f"Expected 8 frames, got {len(frames_rgb)}")
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    out = np.empty((1, size, size, 24), dtype=np.uint8)
    for i, frame in enumerate(frames_rgb):
        _validate_rgb_frame(frame)
        resized = _resize_rgb_fast(_crop_frame_rgb(frame, crop_xyxy), size)
        out[0, :, :, i * 3 : (i + 1) * 3] = resized
    return out


class ClipFrameBuffer:
    """Per-stream rolling clip buffer retaining full-res frames plus 1-level pyrDown cache.

    Callers should treat pushed `frame_rgb` arrays as immutable (standard `iter_frames` yields
    a fresh array per frame; external callers reusing a shared buffer must copy before `push`).
    """

    def __init__(self, maxlen: int = 8, size: int = 224) -> None:
        if maxlen <= 0:
            raise ValueError(f"maxlen must be positive, got {maxlen}")
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}")
        self.maxlen = maxlen
        self.size = size
        self._frames: deque[tuple[np.ndarray, np.ndarray | None, int, int]] = deque(maxlen=maxlen)

    def push(self, frame_rgb: np.ndarray) -> None:
        _validate_rgb_frame(frame_rgb)
        orig_h, orig_w = frame_rgb.shape[:2]
        half_frame: np.ndarray | None = None
        if cv2 is not None and orig_h >= self.size * 2 and orig_w >= self.size * 2:
            half_frame = cv2.pyrDown(frame_rgb)
        self._frames.append((frame_rgb, half_frame, orig_h, orig_w))

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def ready(self) -> bool:
        return len(self._frames) == self.maxlen

    def clear(self) -> None:
        self._frames.clear()

    def stack_nchw_f32(
        self,
        crop_xyxy: tuple[float, float, float, float] | None = None,
        *,
        size: int | None = None,
    ) -> np.ndarray:
        """Stack buffered frames to C-contiguous `(1, maxlen*3, size, size)` float32 in `[0, 1]`."""
        target_size = self.size if size is None else size
        if len(self._frames) != self.maxlen:
            raise ValueError(f"Expected {self.maxlen} frames, got {len(self._frames)}")
        if target_size <= 0:
            raise ValueError(f"size must be positive, got {target_size}")

        out = np.empty((1, self.maxlen * 3, target_size, target_size), dtype=np.float32)
        scale = np.float32(255.0)
        for i, (orig_frame, half_frame, orig_h, orig_w) in enumerate(self._frames):
            roi = _select_buffered_roi(
                orig_frame, half_frame, orig_h, orig_w, crop_xyxy, target_size
            )
            resized = _resize_rgb_fast(roi, target_size)
            np.divide(np.transpose(resized, (2, 0, 1)), scale, out=out[0, i * 3 : (i + 1) * 3])
        return out

    def stack_nhwc_u8(
        self,
        crop_xyxy: tuple[float, float, float, float] | None = None,
        *,
        size: int | None = None,
    ) -> np.ndarray:
        """Stack buffered frames to C-contiguous `(1, size, size, maxlen*3)` uint8."""
        target_size = self.size if size is None else size
        if len(self._frames) != self.maxlen:
            raise ValueError(f"Expected {self.maxlen} frames, got {len(self._frames)}")
        if target_size <= 0:
            raise ValueError(f"size must be positive, got {target_size}")

        out = np.empty((1, target_size, target_size, self.maxlen * 3), dtype=np.uint8)
        for i, (orig_frame, half_frame, orig_h, orig_w) in enumerate(self._frames):
            roi = _select_buffered_roi(
                orig_frame, half_frame, orig_h, orig_w, crop_xyxy, target_size
            )
            out[0, :, :, i * 3 : (i + 1) * 3] = _resize_rgb_fast(roi, target_size)
        return out


def softmax_fight_prob(logits: np.ndarray) -> float:
    """Convert `[1, 2]` logits `[non_fight, fight]` to fight probability in `[0, 1]`."""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        return float(1.0 / (1.0 + np.exp(-np.clip(arr[0], -60.0, 60.0))))
    m = float(np.max(arr[:2]))
    e = np.exp(arr[:2] - m)
    return float(e[1] / np.sum(e))
