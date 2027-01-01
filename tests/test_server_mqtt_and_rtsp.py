"""Regression tests for MQTT BatchPublisher wiring, RTSP handling, and SoC model resolution."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import stat
import sys
import threading
import types
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from backends.pipeline import ViolencePipeline
from backends.sources import iter_frames, redact_source_url, validate_rtsp_url
import ui.server as ui_server
from violence_core import BatchPublisher, DetectionBox, ViolenceAnalyzer, build_payload
from sensecraft_showcase.server import OverlayBox, ShowcaseEngine, make_handler


class _FakeMqttClient:
    def __init__(self, version, client_id: str) -> None:
        self.version = version
        self.client_id = client_id
        self.connected_to: tuple[str, int, int] | None = None
        self.loop_started = False
        self.published: list[tuple[str, str, int]] = []

    def connect(self, host: str, port: int, keepalive: int = 60) -> None:
        self.connected_to = (host, port, keepalive)

    def loop_start(self) -> None:
        self.loop_started = True

    def publish(self, topic: str, payload: str, qos: int = 0) -> None:
        self.published.append((topic, payload, qos))

    def loop_stop(self) -> None:
        self.loop_started = False

    def disconnect(self) -> None:
        pass


def _install_fake_paho(monkeypatch):
    created: list[_FakeMqttClient] = []

    def _factory(version, client_id: str = ""):
        client = _FakeMqttClient(version, client_id)
        created.append(client)
        return client

    fake_client_mod = types.SimpleNamespace(
        CallbackAPIVersion=types.SimpleNamespace(VERSION2="v2"),
        Client=_factory,
    )
    fake_mqtt_mod = types.SimpleNamespace(client=fake_client_mod)
    fake_paho_mod = types.SimpleNamespace(mqtt=fake_mqtt_mod)
    monkeypatch.setitem(sys.modules, "paho", fake_paho_mod)
    monkeypatch.setitem(sys.modules, "paho.mqtt", fake_mqtt_mod)
    monkeypatch.setitem(sys.modules, "paho.mqtt.client", fake_client_mod)
    return created


def test_batch_publisher_rejects_legacy_broker_host_kwarg():
    """Confirm the exact 0.1.0-rc1 bug fails fast when old broker_host kwarg is passed."""
    with pytest.raises(TypeError, match="broker_host"):
        BatchPublisher(broker_host="127.0.0.1")  # type: ignore[call-arg]


def test_ui_server_build_mqtt_publisher_connects_and_publishes(monkeypatch):
    created = _install_fake_paho(monkeypatch)
    monkeypatch.delenv("MQTT_HOST", raising=False)
    monkeypatch.delenv("MQTT_PORT", raising=False)
    monkeypatch.delenv("MQTT_TOPIC_PREFIX", raising=False)

    cfg = {
        "device_id": "rk3576-violence",
        "stream_id": "bus-cam-01",
        "publish_hz": 1.0,
        "mqtt": {"host": "127.0.0.1", "port": 1883, "topic_prefix": "vision/violence"},
    }
    pub = ui_server.build_mqtt_publisher(cfg, cli_mqtt="127.0.0.1")
    assert pub is not None
    assert len(created) == 1
    assert created[0].connected_to == ("127.0.0.1", 1883, 60)
    assert created[0].loop_started is True
    assert created[0].client_id == "violence-rk3576-violence"

    anz = ViolenceAnalyzer(window_size=3, min_hits=1, require_close_interaction=False)
    dets = [DetectionBox(0, "person", 0.9, 100, 100, 180, 300)]
    st = anz.update(dets, frame_width=1280, timestamp_s=1.0, clip_fight_prob=0.92)
    payload = build_payload("rk3576-violence", "bus-cam-01", 1280, 720, dets, st, 1000)
    assert pub.maybe_publish(payload, 10.0) is True
    assert len(created[0].published) == 1
    topic, body, qos = created[0].published[0]
    assert topic == "vision/violence/rk3576-violence/bus-cam-01"
    assert qos == 1
    assert json.loads(body)["schema"] == "violence.alert/1"


def test_batch_publisher_recovers_after_timestamp_rewind():
    pub = BatchPublisher(publish_hz=1.0)
    payload = {"device_id": "d", "stream_id": "s"}
    assert pub.maybe_publish(payload, 10.0) is True
    assert pub.maybe_publish(payload, 10.4) is False
    # Video loop or RTSP reconnect rewinds stream timestamp back to 0.0
    assert pub.maybe_publish(payload, 0.0) is True


def test_rtsp_redaction_and_validation(monkeypatch):
    secret_url = "rtsp://admin:SuperSecretPass99@192.0.2.50:554/media/video1?token=abc123"
    redacted = redact_source_url(secret_url)
    assert "SuperSecretPass99" not in redacted
    assert "admin" not in redacted
    assert "abc123" not in redacted
    assert redacted == "rtsp://***@192.0.2.50:554/media/video1?token=%2A%2A%2A"

    assert validate_rtsp_url(secret_url) == secret_url
    assert validate_rtsp_url("  ") == ""
    with pytest.raises(ValueError):
        validate_rtsp_url("/etc/passwd")
    with pytest.raises(ValueError):
        validate_rtsp_url("http://192.0.2.50/stream")
    with pytest.raises(ValueError):
        validate_rtsp_url("rtsp://bad host/stream")

    class _ClosedCap:
        def isOpened(self) -> bool:
            return False

    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(VideoCapture=lambda _s: _ClosedCap()))
    with pytest.raises(RuntimeError) as exc_info:
        next(iter_frames(secret_url))
    assert "SuperSecretPass99" not in str(exc_info.value)
    assert "admin" not in str(exc_info.value)
    assert "***@192.0.2.50:554" in str(exc_info.value)


def test_rtsp_env_override_and_persistence(tmp_path, monkeypatch):
    state_file = tmp_path / "rtsp_source.json"
    saved_url = "rtsp://ops:SavedPass1@192.0.2.10:554/unicast/c1/s0/live"  # synthetic test credentials
    env_url = "rtsp://ops:EnvPass2@192.0.2.20:554/media/video1"  # synthetic test credentials

    ui_server._save_persisted_rtsp(saved_url, state_path=state_file)
    assert state_file.is_file()
    assert stat.S_IMODE(state_file.stat().st_mode) == 0o600

    monkeypatch.delenv("RTSP_URL", raising=False)
    sources = ui_server._resolve_sources(None, state_path=state_file)
    assert next(iter(sources)) == "rtsp"
    assert sources["rtsp"] == saved_url

    monkeypatch.setenv("RTSP_URL", env_url)
    sources_env = ui_server._resolve_sources(None, state_path=state_file)
    assert next(iter(sources_env)) == "rtsp"
    assert sources_env["rtsp"] == env_url

    monkeypatch.delenv("RTSP_URL", raising=False)
    ui_server._save_persisted_rtsp("", state_path=state_file)
    assert not state_file.exists()
    sources_fallback = ui_server._resolve_sources(None, state_path=state_file)
    assert "rtsp" not in sources_fallback


def test_showcase_http_post_rtsp_redacts_and_persists(tmp_path):
    state_file = tmp_path / "rtsp_source.json"
    engine = ShowcaseEngine(
        manifest={"title": {"en": "Test"}},
        sources={"sample": "sample.mp4"},
        frame_iter_fn=lambda _src: iter([]),
        step_fn=lambda _f, _t, _r, _b: ({}, [], {}),
        backend_label="TEST",
        on_rtsp_update=lambda u: ui_server._save_persisted_rtsp(u, state_path=state_file),
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        bad_req = Request(
            f"http://127.0.0.1:{port}/api/rtsp",
            data=json.dumps({"url": "/etc/passwd"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_info:
            urlopen(bad_req)
        assert exc_info.value.code == 400

        secret_url = "rtsp://user1:TopSecret77@192.0.2.5:554/media/video1"
        ok_req = Request(
            f"http://127.0.0.1:{port}/api/rtsp",
            data=json.dumps({"url": secret_url}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(ok_req) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True
        assert body["active_source"] == "rtsp"
        assert "TopSecret77" not in json.dumps(body)
        assert body["rtsp_url_redacted"] == "rtsp://***@192.0.2.5:554/media/video1"
        assert ui_server._load_persisted_rtsp(state_path=state_file) == secret_url

        with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            state = json.loads(resp.read().decode("utf-8"))
        assert "TopSecret77" not in json.dumps(state)
        assert state["rtsp_url_redacted"] == "rtsp://***@192.0.2.5:554/media/video1"
    finally:
        srv.shutdown()
        srv.server_close()


def test_resolve_model_path_prefers_detected_rk_soc(tmp_path, monkeypatch):
    y3576 = tmp_path / "violence_yolo11n.rk3576.rknn"
    y3588 = tmp_path / "violence_yolo11n.rk3588.rknn"
    c3576 = tmp_path / "violence_clip_mbv3.rk3576.rknn"
    c3588 = tmp_path / "violence_clip_mbv3.rk3588.rknn"
    for p in (y3576, y3588, c3576, c3588):
        p.write_bytes(b"x")
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("CLIP_MODEL_PATH", raising=False)
    monkeypatch.setenv("RK_SOC", "rk3588")

    assert ui_server._resolve_model_path(str(y3576), "MODEL_PATH", "yolo") == str(y3588)
    assert ui_server._resolve_model_path(str(c3576), "CLIP_MODEL_PATH", "clip") == str(c3588)


def test_showcase_run_loop_survives_rtsp_failure_without_leaking_creds():
    secret_url = "rtsp://camuser:LeakCheck99@192.0.2.99:554/stream"
    attempts = {"count": 0}
    failed_once = threading.Event()

    def _flaky_iter(src: str):
        attempts["count"] += 1
        failed_once.set()
        raise RuntimeError(f"Failed to open {src}")
        yield  # pragma: no cover

    engine = ShowcaseEngine(
        manifest={},
        sources={"rtsp": secret_url},
        frame_iter_fn=_flaky_iter,
        step_fn=lambda _f, _t, _r, _b: ({}, [], {}),
        backend_label="TEST",
    )
    engine._interruptible_sleep = lambda _s: (_ for _ in ()).throw(SystemExit())
    with pytest.raises(SystemExit):
        engine.run_loop()
    assert failed_once.is_set()
    assert attempts["count"] == 1
    err = engine.latest_state.get("source_error") or ""
    assert "LeakCheck99" not in err
    assert "***@192.0.2.99:554" in err


def test_empty_source_boot_and_rtsp_transition(tmp_path, monkeypatch):
    """When samples/ is empty and no RTSP_URL is set, server boots cleanly in waiting state
    and starts processing immediately once a valid RTSP URL is submitted via POST /api/rtsp."""
    import numpy as np

    monkeypatch.setattr(ui_server, "ROOT", tmp_path)
    monkeypatch.delenv("RTSP_URL", raising=False)
    state_file = tmp_path / "data" / "rtsp_source.json"

    sources = ui_server._resolve_sources(None, state_path=state_file)
    assert sources == {}

    processed = threading.Event()
    stop_gen = threading.Event()
    seen_sources: list[str] = []

    def _frame_iter(src: str):
        seen_sources.append(src)
        if stop_gen.is_set():
            return
        yield np.zeros((32, 32, 3), dtype=np.uint8), 1.0, False
        while not stop_gen.wait(0.05):
            yield np.zeros((32, 32, 3), dtype=np.uint8), 1.2, False

    def _step(_frame, _ts, _reset, _behind):
        processed.set()
        return {"device_id": "test-dev", "alarm": {"active": False}}, [], {}

    engine = ShowcaseEngine(
        manifest={"title": {"en": "Violence Test"}},
        sources=sources,
        frame_iter_fn=_frame_iter,
        step_fn=_step,
        backend_label="TEST",
        on_rtsp_update=lambda u: ui_server._save_persisted_rtsp(u, state_path=state_file),
    )
    loop_thread = threading.Thread(target=engine.run_loop, daemon=True)
    loop_thread.start()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = srv.server_address[1]
    http_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    http_thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            assert b"SenseCraft Vision Showcase" in resp.read()

        with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            assert resp.status == 200
            initial = json.loads(resp.read().decode("utf-8"))
        assert initial["sources"] == []
        assert initial["active_source"] is None
        assert initial["waiting_for_source"] is True
        assert initial["rtsp_url_redacted"] == ""
        assert initial["source_error"] is None
        assert not processed.is_set()

        secret_url = "rtsp://user:s3cr3t@127.0.0.1:554/s"
        post_req = Request(
            f"http://127.0.0.1:{port}/api/rtsp",
            data=json.dumps({"url": secret_url}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(post_req) as resp:
            assert resp.status == 200
            post_body = json.loads(resp.read().decode("utf-8"))
        assert post_body["ok"] is True
        assert post_body["active_source"] == "rtsp"
        assert post_body["waiting_for_source"] is False
        assert "s3cr3t" not in json.dumps(post_body)
        assert post_body["rtsp_url_redacted"] == "rtsp://***@127.0.0.1:554/s"

        assert processed.wait(timeout=3.0), "Engine did not start processing after POST /api/rtsp"
        assert seen_sources == [secret_url]

        # Wait briefly for annotate_jpeg + latest_state update to complete after step_fn returns
        active_state: dict = {}
        for _ in range(30):
            with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                active_state = json.loads(resp.read().decode("utf-8"))
            if active_state.get("payload", {}).get("device_id") == "test-dev":
                break
            threading.Event().wait(0.05)

        assert active_state["active_source"] == "rtsp"
        assert active_state["waiting_for_source"] is False
        assert active_state["sources"] == ["rtsp"]
        assert "s3cr3t" not in json.dumps(active_state)
        assert active_state["rtsp_url_redacted"] == "rtsp://***@127.0.0.1:554/s"
        assert active_state["payload"]["device_id"] == "test-dev"
        with urlopen(f"http://127.0.0.1:{port}/api/frame.jpg") as resp:
            assert resp.status == 200
            assert resp.read().startswith(b"\xff\xd8")

        # Clearing RTSP with no sample fallbacks returns cleanly to waiting state
        clear_req = Request(
            f"http://127.0.0.1:{port}/api/rtsp",
            data=json.dumps({"url": ""}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(clear_req) as resp:
            clear_body = json.loads(resp.read().decode("utf-8"))
        assert clear_body["ok"] is True
        assert clear_body["active_source"] is None
        assert clear_body["sources"] == []
        assert clear_body["waiting_for_source"] is True
        assert not state_file.exists()
    finally:
        stop_gen.set()
        engine.stop()
        srv.shutdown()
        srv.server_close()
        loop_thread.join(timeout=2.0)
        http_thread.join(timeout=2.0)
        assert not loop_thread.is_alive(), "background frame loop thread leaked"
        assert not http_thread.is_alive(), "HTTP server thread leaked"


def _make_stub_violence_step():
    class _StubDetector:
        def detect(self, _frame):
            return [DetectionBox(0, "person", 0.91, 10.0, 10.0, 40.0, 60.0)]

    cfg = {
        "device_id": "stub-rk3576",
        "stream_id": "bus-01",
        "analyzer": {"window_size": 3, "min_hits": 1, "require_close_interaction": False},
    }
    return ui_server._build_step_fn(ViolencePipeline(cfg, _StubDetector()))


def test_http_contract_with_samples_and_frame_503_to_200(tmp_path, monkeypatch):
    """Startup matrix Case 1 (violence :8081): explicit samples/, endpoints, 503->200 frame."""
    import numpy as np

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    (samples_dir / "demo_clip.mp4").write_bytes(b"stub-mp4")
    state_file = tmp_path / "state" / "rtsp_source.json"
    monkeypatch.setattr(ui_server, "ROOT", tmp_path)
    monkeypatch.delenv("RTSP_URL", raising=False)
    monkeypatch.setenv("RTSP_STATE_PATH", str(state_file))

    sources = ui_server._resolve_sources(None)
    assert list(sources.keys()) == ["demo_clip"]

    release_frame = threading.Event()
    frame_done = threading.Event()
    stop_gen = threading.Event()

    def _stub_frames(_src: str):
        release_frame.wait(timeout=5.0)
        if stop_gen.is_set():
            return
        yield np.full((64, 64, 3), 90, dtype=np.uint8), 1.0, False
        frame_done.set()
        while not stop_gen.wait(0.05):
            yield np.full((64, 64, 3), 90, dtype=np.uint8), 1.2, False

    manifest = json.loads((Path(__file__).resolve().parents[1] / "ui" / "manifest.json").read_text(encoding="utf-8"))
    engine = ShowcaseEngine(
        manifest=manifest,
        sources=sources,
        frame_iter_fn=_stub_frames,
        step_fn=_make_stub_violence_step(),
        backend_label="STUB · 2-Stage",
        on_rtsp_update=ui_server._save_persisted_rtsp,
    )
    loop_thread = threading.Thread(target=engine.run_loop, daemon=True)
    loop_thread.start()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = srv.server_address[1]
    http_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    http_thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            assert b"html" in resp.read().lower()
        with urlopen(f"http://127.0.0.1:{port}/tokens.css") as resp:
            assert resp.status == 200
            assert b"--" in resp.read()
        with urlopen(f"http://127.0.0.1:{port}/api/manifest") as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["title"] == manifest["title"]
        with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            assert resp.status == 200
            st0 = json.loads(resp.read().decode("utf-8"))
            assert st0["active_source"] == "demo_clip"
            assert st0["waiting_for_source"] is False

        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"http://127.0.0.1:{port}/api/frame.jpg")
        assert exc_info.value.code == 503

        release_frame.set()
        assert frame_done.wait(timeout=3.0)
        jpg_bytes = b""
        for _ in range(40):
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/frame.jpg") as resp:
                    assert resp.status == 200
                    jpg_bytes = resp.read()
                    break
            except HTTPError as err:
                assert err.code == 503
                threading.Event().wait(0.05)
        assert jpg_bytes.startswith(b"\xff\xd8")

        secret_url = "rtsp://ops:ContractPass2@192.0.2.41:554/stream"  # synthetic test credentials
        req = Request(
            f"http://127.0.0.1:{port}/api/rtsp",
            data=json.dumps({"url": secret_url}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True
        assert body["active_source"] == "rtsp"
        assert "ContractPass2" not in json.dumps(body)
        assert body["rtsp_url_redacted"] == "rtsp://***@192.0.2.41:554/stream"
    finally:
        stop_gen.set()
        release_frame.set()
        engine.stop()
        srv.shutdown()
        srv.server_close()
        loop_thread.join(timeout=2.0)
        http_thread.join(timeout=2.0)
        assert not loop_thread.is_alive(), "background frame loop thread leaked"
        assert not http_thread.is_alive(), "HTTP server thread leaked"


def test_http_contract_missing_samples_with_rtsp_url(tmp_path, monkeypatch):
    """Startup matrix Case 2 (violence :8081): missing samples/ + RTSP_URL switches to rtsp."""
    import numpy as np

    state_file = tmp_path / "state" / "rtsp_source.json"
    rtsp_url = "rtsp://ops:RtspCase2@192.0.2.42:554/live"  # synthetic test credentials
    monkeypatch.setattr(ui_server, "ROOT", tmp_path)
    monkeypatch.setenv("RTSP_URL", rtsp_url)
    monkeypatch.setenv("RTSP_STATE_PATH", str(state_file))

    sources = ui_server._resolve_sources(None)
    assert sources == {"rtsp": rtsp_url}

    seen: list[str] = []
    ready = threading.Event()
    stop_gen = threading.Event()

    def _stub_frames(src: str):
        seen.append(src)
        if stop_gen.is_set():
            return
        yield np.zeros((64, 64, 3), dtype=np.uint8), 0.5, False
        ready.set()
        while not stop_gen.wait(0.05):
            yield np.zeros((64, 64, 3), dtype=np.uint8), 0.7, False

    engine = ShowcaseEngine(
        manifest={"title": {"en": "Violence"}},
        sources=sources,
        frame_iter_fn=_stub_frames,
        step_fn=_make_stub_violence_step(),
        backend_label="STUB",
    )
    loop_thread = threading.Thread(target=engine.run_loop, daemon=True)
    loop_thread.start()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = srv.server_address[1]
    http_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    http_thread.start()
    try:
        assert ready.wait(timeout=3.0)
        assert seen == [rtsp_url]
        jpg_bytes = b""
        for _ in range(40):
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/frame.jpg") as resp:
                    assert resp.status == 200
                    jpg_bytes = resp.read()
                    break
            except HTTPError:
                threading.Event().wait(0.05)
        assert jpg_bytes.startswith(b"\xff\xd8")
        with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["active_source"] == "rtsp"
        assert st["waiting_for_source"] is False
        assert "RtspCase2" not in json.dumps(st)
        assert st["rtsp_url_redacted"] == "rtsp://***@192.0.2.42:554/live"
    finally:
        stop_gen.set()
        engine.stop()
        srv.shutdown()
        srv.server_close()
        loop_thread.join(timeout=2.0)
        http_thread.join(timeout=2.0)
        assert not loop_thread.is_alive(), "background frame loop thread leaked"
        assert not http_thread.is_alive(), "HTTP server thread leaked"


def test_http_contract_waiting_frame_503_and_cli_default_port_8081(tmp_path, monkeypatch):
    """Startup matrix Case 3 + m1: waiting state returns 503 and real CLI defaults to port 8081."""
    state_file = tmp_path / "state" / "rtsp_source.json"
    monkeypatch.setattr(ui_server, "ROOT", tmp_path)
    monkeypatch.delenv("RTSP_URL", raising=False)
    monkeypatch.setenv("RTSP_STATE_PATH", str(state_file))

    sources = ui_server._resolve_sources(None)
    assert sources == {}
    engine = ShowcaseEngine(
        manifest={"title": {"en": "Violence"}},
        sources=sources,
        frame_iter_fn=lambda _s: iter([]),
        step_fn=_make_stub_violence_step(),
        backend_label="STUB",
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = srv.server_address[1]
    http_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    http_thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["waiting_for_source"] is True
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"http://127.0.0.1:{port}/api/frame.jpg")
        assert exc_info.value.code == 503
    finally:
        srv.shutdown()
        srv.server_close()
        http_thread.join(timeout=2.0)
        assert not http_thread.is_alive(), "HTTP server thread leaked"

    # Real CLI entrypoint port default (8081) and explicit --port override
    board_cfg = tmp_path / "board.yaml"
    board_cfg.write_text(
        "device_id: test-rk3576\nstream_id: bus-01\nbackend: onnx\nmodel_path: /tmp/fake.onnx\n",
        encoding="utf-8",
    )
    captured: list[dict] = []

    class _StubDetector:
        def detect(self, _frame):
            return []

    monkeypatch.setattr(ui_server, "make_detector", lambda _b, _c: _StubDetector())
    monkeypatch.setattr(ui_server, "make_clip_classifier", lambda *_a, **_kw: None)
    monkeypatch.setattr(ui_server, "run_showcase", lambda **kwargs: captured.append(kwargs))
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("CLIP_MODEL_PATH", raising=False)

    monkeypatch.setattr(
        sys,
        "argv",
        ["server.py", "--board", str(board_cfg), "--source", "demo=demo.mp4", "--mqtt", "none"],
    )
    ui_server.main()
    assert captured[-1]["port"] == 8081

    monkeypatch.setattr(
        sys,
        "argv",
        ["server.py", "--board", str(board_cfg), "--source", "demo=demo.mp4", "--mqtt", "none", "--port", "9091"],
    )
    ui_server.main()
    assert captured[-1]["port"] == 9091
