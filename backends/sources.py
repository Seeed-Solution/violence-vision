"""Single-threaded frame sources (never share cv2.VideoCapture.read across threads)."""
from __future__ import annotations

import glob
import os
import threading
from typing import Iterator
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
    """Yield `(rgb_frame, timestamp_s)` from an image dir, video file, or RTSP URL."""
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

    if source.lower().startswith(("rtsp://", "rtsps://")):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

    lock = threading.Lock()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {redact_source_url(source)}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    frame_idx = 0
    try:
        while True:
            with lock:
                ok, bgr = cap.read()
            if not ok:
                break
            ts_s = frame_idx / fps
            frame_idx += 1
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ts_s
    finally:
        cap.release()
