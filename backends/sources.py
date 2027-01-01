"""Frame sources: every consumer gets frames `interval_s` apart, from files and live streams alike."""
from __future__ import annotations

from collections import deque
import glob
import os
import threading
import time
from typing import Iterator, NamedTuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np

_SENSITIVE_QUERY_KEYS = {"password", "pass", "pwd", "token", "auth", "secret", "key"}


def redact_source_url(source: str) -> str:
    """Redact credentials in URLs (e.g., RTSP user:pass) before logging or API exposure."""
    if not source or "://" not in source:
        return source
    try:
        parsed = urlsplit(source)
    except ValueError:
        return "<invalid-url>"
    if not parsed.scheme:
        return source

    netloc = parsed.netloc
    if parsed.username is not None or parsed.password is not None:
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        netloc = f"***@{host}{port}"

    query = parsed.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        redacted_pairs = [
            (k, "***" if k.lower() in _SENSITIVE_QUERY_KEYS else v) for k, v in pairs
        ]
        query = urlencode(redacted_pairs)

    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))


def validate_rtsp_url(raw: str) -> str:
    """Validate an RTSP/RTSPS URL (or empty string to clear override)."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("RTSP URL must not contain whitespace or control characters")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"rtsp", "rtsps"}:
        raise ValueError("RTSP URL must start with rtsp:// or rtsps://")
    if not parsed.hostname:
        raise ValueError("RTSP URL must include a valid host")
    return cleaned


def iter_frames(source: str) -> Iterator[tuple[np.ndarray, float]]:
    """Yield every `(rgb_frame, timestamp_s)` of an image directory or video file."""
    if os.path.isdir(source):
        from PIL import Image

        paths = sorted(
            p
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp")
            for p in glob.glob(os.path.join(source, ext))
        )
        for idx, path in enumerate(paths):
            with Image.open(path) as im:
                yield np.asarray(im.convert("RGB"), dtype=np.uint8), idx * 0.2
        return

    import cv2

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {redact_source_url(source)}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    frame_idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            ts_s = frame_idx / fps
            frame_idx += 1
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ts_s
    finally:
        cap.release()


class Sample(NamedTuple):
    """One sampled frame. `frame_rgb` is None while a live stream delivers no picture."""

    frame_rgb: np.ndarray | None
    ts_s: float
    behind: bool = False  # newer samples are already waiting


class IntervalSampler:
    """Pick frames `interval_s` apart by timestamp, keeping the average rate."""

    def __init__(self, interval_s: float) -> None:
        self.interval_s = interval_s
        self.next_s: float | None = None

    def take(self, ts_s: float) -> bool:
        if self.next_s is not None and ts_s + 1e-6 < self.next_s:
            return False
        following = ts_s if self.next_s is None else self.next_s
        self.next_s = following + self.interval_s
        if self.next_s <= ts_s:  # the source skipped ahead
            self.next_s = ts_s + self.interval_s
        return True


def iter_file_samples(source: str, interval_s: float, realtime: bool = False) -> Iterator[Sample]:
    """Sample a file by media time; `realtime` plays it at normal speed on the monotonic clock."""
    sampler = IntervalSampler(interval_s)
    start = time.monotonic() if realtime else 0.0
    for frame, media_s in iter_frames(source):
        if not sampler.take(media_s):
            continue
        ts_s = start + media_s
        lag = time.monotonic() - ts_s if realtime else 0.0
        if lag < 0:
            time.sleep(-lag)
        yield Sample(frame, ts_s, behind=lag > interval_s)


def iter_live_samples(
    url: str, interval_s: float, lost_after_s: float = 2.0, max_pending: int = 8
) -> Iterator[Sample]:
    """Sample a live stream on the monotonic clock, independent of how long inference takes.

    `retail_core` owns the decoder: it drains the stream, hands out the newest frame only, and
    reconnects by itself. Without a frame for `lost_after_s` a `Sample(None, ...)` is yielded,
    then one per second until the picture is back.
    """
    from retail_core.native import NativeVideoSource

    source = NativeVideoSource(url, read_timeout_ms=500)
    pending: deque[tuple[np.ndarray, float]] = deque(maxlen=max_pending)
    cond = threading.Condition()
    stopped = threading.Event()

    def reader() -> None:
        sampler = IntervalSampler(interval_s)
        try:
            while not stopped.is_set():
                if sampler.next_s is not None:
                    stopped.wait(max(0.0, sampler.next_s - time.monotonic()))
                bgr = source.read()
                now = time.monotonic()
                if bgr is not None and sampler.take(now):
                    with cond:
                        pending.append((bgr, now))
                        cond.notify()
        finally:
            source.close()

    thread = threading.Thread(target=reader, name="live-sampler", daemon=True)
    thread.start()
    lost_at = time.monotonic() + lost_after_s
    try:
        while True:
            with cond:
                cond.wait_for(lambda: pending, timeout=max(0.0, lost_at - time.monotonic()))
                item = pending.popleft() if pending else None
                behind = bool(pending)
            if item is None:
                now = time.monotonic()
                if not thread.is_alive():
                    raise RuntimeError(f"video reader stopped for {redact_source_url(url)}")
                lost_at = now + 1.0
                yield Sample(None, now)
                continue
            bgr, ts_s = item
            lost_at = time.monotonic() + lost_after_s
            yield Sample(bgr[:, :, ::-1].copy(), ts_s, behind)
    finally:
        stopped.set()
        thread.join(timeout=5.0)


def iter_samples(source: str, interval_s: float) -> Iterator[Sample]:
    """Real-time samples of an RTSP stream or a demo file."""
    if source.lower().startswith(("rtsp://", "rtsps://")):
        return iter_live_samples(source, interval_s)
    return iter_file_samples(source, interval_s, realtime=True)
