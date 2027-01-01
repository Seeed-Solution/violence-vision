"""Generic config-driven SenseCraft Web Showcase server for edge vision apps."""
from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse, urlsplit, urlunsplit

_SENSITIVE_QUERY_KEYS = {"password", "pass", "pwd", "token", "auth", "secret", "key"}
_MAX_POST_BYTES = 4096


@dataclass(frozen=True)
class OverlayBox:
    """Normalized pixel box to draw on the showcase frame."""

    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def redact_url(source: str) -> str:
    """Redact credentials in URLs before logging or returning over HTTP."""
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
        query = urlencode(
            [(k, "***" if k.lower() in _SENSITIVE_QUERY_KEYS else v) for k, v in pairs]
        )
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


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    s = hex_color.lstrip("#")
    if len(s) != 6:
        return (143, 195, 31)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _load_font(font_px: int):
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, font_px)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate_jpeg(
    frame_rgb: Any,
    boxes: list[OverlayBox],
    colors: dict[str, str],
    overlay_tag: str | None = None,
    alarm_active: bool = False,
) -> bytes:
    """Draw bounding boxes and optional status tag onto an RGB frame and encode JPEG."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(im)
    h = im.height
    font_px = max(12, int(round(h * 0.028)))
    font = _load_font(font_px)
    line_w = max(2, int(round(h / 240)))

    for b in boxes:
        rgb = _hex_to_rgb(colors.get(b.label, "#8FC31F"))
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=rgb, width=line_w)
        txt = f"{b.label} {b.confidence:.2f}"
        ty = max(2.0, b.y1 - font_px - 4)
        draw.text((b.x1 + 4, ty), txt, fill=rgb, font=font)
    if overlay_tag:
        tag_rgb = (255, 77, 79) if alarm_active else (227, 115, 24)
        bbox = draw.textbbox((0, 0), overlay_tag, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([6, 6, 18 + tw, 14 + th], fill=(15, 23, 42))
        draw.text((12, 9), overlay_tag, fill=tag_rgb, font=font)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class ShowcaseEngine:
    """Background inference loop feeding HTTP state & JPEG frames."""

    def __init__(
        self,
        manifest: dict[str, Any],
        sources: dict[str, str],
        frame_iter_fn: Callable[[str], Iterator[tuple[Any, float, bool]]],
        step_fn: Callable[..., tuple[dict[str, Any], list[OverlayBox], dict[str, Any]] | None],
        backend_label: str,
        on_rtsp_update: Callable[[str], None] | None = None,
    ) -> None:
        self.manifest = manifest
        self.sources = dict(sources)
        self.active_source: str | None = next(iter(self.sources), None)
        self.frame_iter_fn = frame_iter_fn
        self.step_fn = step_fn
        self.backend_label = backend_label
        self.on_rtsp_update = on_rtsp_update
        self.lock = threading.Lock()
        self.latest_jpeg = b""
        self.rtsp_url_redacted = redact_url(self.sources["rtsp"]) if "rtsp" in self.sources else ""
        self.source_error: str | None = None
        self.latest_state: dict[str, Any] = {
            "backend_label": backend_label,
            "infer_ms": 0.0,
            "sources": list(self.sources.keys()),
            "active_source": self.active_source,
            "rtsp_url_redacted": self.rtsp_url_redacted,
            "source_error": None,
            "waiting_for_source": self.active_source is None,
            "video_status": "connecting",
            "payload": {},
        }
        self._switch_flag = False
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Signal the background frame loop to stop cleanly."""
        self._stop_event.set()
        with self.lock:
            self._switch_flag = True

    def _forget_picture(self, video_status: str) -> None:
        """Never leave an old frame or result on screen; call with the lock held."""
        self.latest_jpeg = b""
        self.latest_state = {**self.latest_state, "video_status": video_status, "payload": {}, "infer_ms": 0.0}

    def switch_source(self, name: str) -> bool:
        with self.lock:
            if name not in self.sources:
                return False
            self.active_source = name
            self.source_error = None
            self._forget_picture("connecting")
            self.latest_state["active_source"] = name
            self.latest_state["source_error"] = None
            self.latest_state["waiting_for_source"] = False
            self._switch_flag = True
        return True

    def set_rtsp_source(self, url: str) -> tuple[bool, str]:
        """Set or clear the runtime RTSP source; never exposes raw credentials."""
        try:
            cleaned = validate_rtsp_url(url)
        except ValueError as exc:
            return False, str(exc)

        with self.lock:
            if cleaned:
                new_sources = {"rtsp": cleaned}
                for k, v in self.sources.items():
                    if k != "rtsp":
                        new_sources[k] = v
                self.sources = new_sources
                self.active_source = "rtsp"
                self.rtsp_url_redacted = redact_url(cleaned)
            else:
                remaining = {k: v for k, v in self.sources.items() if k != "rtsp"}
                self.sources = remaining
                if self.active_source == "rtsp":
                    self.active_source = next(iter(self.sources), None)
                self.rtsp_url_redacted = ""

            self._forget_picture("connecting")
            self.source_error = None
            self.latest_state["sources"] = list(self.sources.keys())
            self.latest_state["active_source"] = self.active_source
            self.latest_state["rtsp_url_redacted"] = self.rtsp_url_redacted
            self.latest_state["source_error"] = None
            self.latest_state["waiting_for_source"] = self.active_source is None
            self._switch_flag = True
            has_fallback = self.active_source is not None

        if self.on_rtsp_update is not None:
            try:
                self.on_rtsp_update(cleaned)
            except Exception as exc:
                print(f"[rtsp] persist error ({exc})", flush=True)

        if cleaned:
            print(f"[rtsp] switched to {redact_url(cleaned)}", flush=True)
        elif has_fallback:
            print("[rtsp] cleared override; reverted to fallback source", flush=True)
        else:
            print("[rtsp] cleared override; waiting for video source", flush=True)
        return True, ""

    def _interruptible_sleep(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not self._stop_event.is_set():
            with self.lock:
                if self._switch_flag:
                    return
            self._stop_event.wait(0.05)

    def run_loop(self) -> None:
        colors = self.manifest.get("colors", {})
        while not self._stop_event.is_set():
            with self.lock:
                src_name = self.active_source
                src_path = self.sources.get(src_name) if src_name is not None else None
                self._switch_flag = False
            if not src_name or not src_path:
                self._interruptible_sleep(1.0)
                continue
            reset = True
            try:
                # The iterator sets the pace; ts_s is on the monotonic clock.
                for frame_rgb, ts_s, behind in self.frame_iter_fn(src_path):
                    if self._stop_event.is_set():
                        break
                    with self.lock:
                        if self._switch_flag:
                            break
                    t0 = time.perf_counter()
                    result = self.step_fn(frame_rgb, ts_s, reset, behind)
                    reset = False
                    if result is None:  # the frame was only buffered
                        continue
                    payload, boxes, extra = result
                    infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    alarm_active = bool((payload.get("alarm") or {}).get("active", False))
                    jpg = b"" if frame_rgb is None else annotate_jpeg(
                        frame_rgb,
                        boxes,
                        colors=colors,
                        overlay_tag=extra.get("overlay_tag"),
                        alarm_active=alarm_active,
                    )
                    with self.lock:
                        if self._switch_flag or self._stop_event.is_set():
                            break
                        self.source_error = None
                        state = {
                            "backend_label": self.backend_label,
                            "infer_ms": infer_ms,
                            "sources": list(self.sources.keys()),
                            "active_source": src_name,
                            "rtsp_url_redacted": self.rtsp_url_redacted,
                            "source_error": None,
                            "waiting_for_source": False,
                            "video_status": payload.get("video_status", "ok"),
                            "frame_age_ms": round((time.monotonic() - ts_s) * 1000.0),
                            "payload": payload,
                        }
                        for k, v in extra.items():
                            if k != "overlay_tag":
                                state[k] = v
                        self.latest_jpeg = jpg
                        self.latest_state = state
                if reset and not self._stop_event.is_set():
                    self._interruptible_sleep(0.2)
            except Exception as exc:
                safe_src = redact_url(src_path)
                err_msg = str(exc).replace(src_path, safe_src)
                print(f"[source] error on {src_name} ({safe_src}): {err_msg}", flush=True)
                with self.lock:
                    if not self._switch_flag and self.active_source == src_name:
                        self._forget_picture("lost")
                        self.source_error = err_msg
                        self.latest_state = {
                            **self.latest_state,
                            "sources": list(self.sources.keys()),
                            "active_source": src_name,
                            "rtsp_url_redacted": self.rtsp_url_redacted,
                            "source_error": err_msg,
                            "waiting_for_source": False,
                        }
                self._interruptible_sleep(3.0)


def make_handler(engine: ShowcaseEngine) -> type[BaseHTTPRequestHandler]:
    ui_dir = Path(__file__).resolve().parent

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = (ui_dir / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/tokens.css":
                body = (ui_dir / "tokens.css").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/css; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/manifest":
                self._send_json(200, engine.manifest)
            elif parsed.path == "/api/state":
                with engine.lock:
                    state = dict(engine.latest_state)
                self._send_json(200, state)
            elif parsed.path == "/api/frame.jpg":
                with engine.lock:
                    jpg = engine.latest_jpeg
                self.send_response(200 if jpg else 503)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                if jpg:
                    self.wfile.write(jpg)
            elif parsed.path == "/api/switch":
                qs = parse_qs(parsed.query)
                name = qs.get("name", [""])[0]
                ok = engine.switch_source(name)
                self.send_response(200 if ok else 404)
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/rtsp":
                self.send_response(404)
                self.end_headers()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                return
            if length < 0 or length > _MAX_POST_BYTES:
                self._send_json(413, {"ok": False, "error": "Request body too large"})
                return
            raw_body = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw_body.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
            except Exception:
                self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
                return

            ok, err = engine.set_rtsp_source(str(data.get("url", "")))
            if not ok:
                self._send_json(400, {"ok": False, "error": err})
                return
            with engine.lock:
                resp = {
                    "ok": True,
                    "active_source": engine.active_source,
                    "sources": list(engine.sources.keys()),
                    "rtsp_url_redacted": engine.rtsp_url_redacted,
                    "waiting_for_source": engine.active_source is None,
                }
            self._send_json(200, resp)

    return Handler


def run_showcase(
    manifest: dict[str, Any],
    sources: dict[str, str],
    frame_iter_fn: Callable[[str], Iterator[tuple[Any, float, bool]]],
    step_fn: Callable[..., tuple[dict[str, Any], list[OverlayBox], dict[str, Any]] | None],
    backend_label: str,
    host: str = "0.0.0.0",
    port: int = 8080,
    on_rtsp_update: Callable[[str], None] | None = None,
) -> None:
    """Start the SenseCraft-styled showcase HTTP server."""
    engine = ShowcaseEngine(
        manifest,
        sources,
        frame_iter_fn,
        step_fn,
        backend_label,
        on_rtsp_update=on_rtsp_update,
    )
    threading.Thread(target=engine.run_loop, daemon=True).start()
    srv = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"SenseCraft Vision Showcase listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()
