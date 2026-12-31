"""Unit tests for RKNN core_mask resolution, SoC guardrails, YAML parsing, cleanup, and NHWC uint8 clip path."""
from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest
import yaml

from backends import rknn_common
from backends.clip_preprocess import ClipFrameBuffer
from backends.rknn_clip import RknnClipClassifier
from backends.rknn_common import detect_rk_soc, init_rknn_runtime, resolve_rknn_core_mask
from backends.rknn_yolo import RknnYoloDetector
import tools.run as run_cli
import ui.server as ui_server


def _make_fake_rknn_cls(
    *,
    load_ret: int = 0,
    init_ret: int = 0,
    include_core_all: bool = True,
    load_exc: Exception | None = None,
    init_exc: Exception | None = None,
    release_exc: Exception | None = None,
):
    instances: list = []

    class _FakeRKNNLite:
        NPU_CORE_AUTO = 0
        NPU_CORE_0 = 1
        NPU_CORE_1 = 2
        NPU_CORE_0_1 = 3
        NPU_CORE_2 = 4
        NPU_CORE_0_1_2 = 7
        if include_core_all:
            NPU_CORE_ALL = 0xFFFF

        def __init__(self) -> None:
            self.loaded: list[str] = []
            self.init_calls: list[tuple[tuple, dict]] = []
            self.inference_calls: list[tuple[list[np.ndarray], str | None]] = []
            self.released = 0
            instances.append(self)

        def load_rknn(self, path: str) -> int:
            self.loaded.append(path)
            if load_exc is not None:
                raise load_exc
            return load_ret

        def init_runtime(self, *args, **kwargs) -> int:
            self.init_calls.append((args, kwargs))
            if init_exc is not None:
                raise init_exc
            return init_ret

        def inference(self, inputs, data_format=None):
            self.inference_calls.append((inputs, data_format))
            return [np.array([[0.1, 2.4]], dtype=np.float32)]

        def release(self) -> None:
            self.released += 1
            if release_exc is not None:
                raise release_exc

    return _FakeRKNNLite, instances


def _install_fake_rknnlite(monkeypatch, cls):
    api_mod = types.SimpleNamespace(RKNNLite=cls)
    root_mod = types.SimpleNamespace(api=api_mod)
    monkeypatch.setitem(sys.modules, "rknnlite", root_mod)
    monkeypatch.setitem(sys.modules, "rknnlite.api", api_mod)


def test_detect_rk_soc_priority_and_fail_fast_on_typo(tmp_path, monkeypatch):
    compat = tmp_path / "compatible"
    compat.write_bytes(b"rockchip,rk3588-evb\x00rockchip,rk3588\x00")
    monkeypatch.setattr(rknn_common, "_DEVICE_TREE_COMPATIBLE", compat)
    monkeypatch.delenv("RK_SOC", raising=False)

    assert detect_rk_soc() == "rk3588"
    assert ui_server._detect_rk_soc() == "rk3588"

    monkeypatch.setenv("RK_SOC", "RK3576")
    assert detect_rk_soc() == "rk3576"
    assert ui_server._detect_rk_soc() == "rk3576"

    assert detect_rk_soc("rv1126b") == "rv1126b"

    # Typo / unknown non-empty RK_SOC or explicit soc must fail fast instead of skipping device-tree
    with pytest.raises(ValueError, match="Unsupported RK SoC"):
        detect_rk_soc("rk3599")
    monkeypatch.setenv("RK_SOC", "rk3576_typo")
    with pytest.raises(ValueError, match="Unsupported RK_SOC"):
        detect_rk_soc()
    with pytest.raises(ValueError, match="Unsupported RK_SOC"):
        ui_server._resolve_model_path(str(tmp_path / "m.rknn"), "MODEL_PATH", "yolo")

    # Missing device-tree with unset RK_SOC -> unknown / None
    monkeypatch.delenv("RK_SOC", raising=False)
    monkeypatch.setattr(rknn_common, "_DEVICE_TREE_COMPATIBLE", tmp_path / "missing")
    assert detect_rk_soc() == "unknown"
    assert ui_server._detect_rk_soc() is None


def test_resolve_core_mask_defaults_env_and_explicit_override(tmp_path, monkeypatch):
    fake_cls, _ = _make_fake_rknn_cls(include_core_all=True)
    monkeypatch.delenv("RKNN_CORE_MASK", raising=False)
    monkeypatch.setenv("RK_SOC", "rk3588")

    assert resolve_rknn_core_mask(fake_cls) == (fake_cls.NPU_CORE_AUTO, "auto")

    monkeypatch.setenv("RKNN_CORE_MASK", "   ")
    assert resolve_rknn_core_mask(fake_cls) == (fake_cls.NPU_CORE_AUTO, "auto")

    for raw, expected in [
        ("Auto", (fake_cls.NPU_CORE_AUTO, "auto")),
        ("0", (fake_cls.NPU_CORE_0, "0")),
        ("1", (fake_cls.NPU_CORE_1, "1")),
        ("2", (fake_cls.NPU_CORE_2, "2")),
        ("0_1", (fake_cls.NPU_CORE_0_1, "0_1")),
        ("01", (fake_cls.NPU_CORE_0_1, "0_1")),
        ("0_1_2", (fake_cls.NPU_CORE_0_1_2, "0_1_2")),
        ("012", (fake_cls.NPU_CORE_0_1_2, "0_1_2")),
        (" ALL ", (fake_cls.NPU_CORE_ALL, "all")),
    ]:
        monkeypatch.setenv("RKNN_CORE_MASK", raw)
        assert resolve_rknn_core_mask(fake_cls) == expected

    # Explicit parameter overrides env
    monkeypatch.setenv("RKNN_CORE_MASK", "2")
    assert resolve_rknn_core_mask(fake_cls, core_mask="1") == (fake_cls.NPU_CORE_1, "1")
    assert resolve_rknn_core_mask(fake_cls, core_mask=3) == (fake_cls.NPU_CORE_0_1, "0_1")

    # M1: Integer NPU_CORE_ALL (65535) and 7 on rk3588 & fallback when NPU_CORE_ALL absent
    assert resolve_rknn_core_mask(fake_cls, core_mask=65535, soc="rk3588") == (65535, "all")
    assert resolve_rknn_core_mask(fake_cls, core_mask=7, soc="rk3588") == (7, "0_1_2")

    no_all_cls, _ = _make_fake_rknn_cls(include_core_all=False)
    assert resolve_rknn_core_mask(no_all_cls, core_mask="all", soc="rk3588") == (7, "0_1_2")
    assert resolve_rknn_core_mask(no_all_cls, core_mask=65535, soc="rk3588") == (7, "0_1_2")

    # Unknown SoC (missing device-tree) still works cleanly via init_rknn_runtime and resolve
    monkeypatch.delenv("RK_SOC", raising=False)
    monkeypatch.delenv("RKNN_CORE_MASK", raising=False)
    monkeypatch.setattr(rknn_common, "_DEVICE_TREE_COMPATIBLE", tmp_path / "missing")
    assert resolve_rknn_core_mask(no_all_cls, core_mask="all") == (7, "0_1_2")
    assert resolve_rknn_core_mask(no_all_cls, core_mask=65535) == (7, "0_1_2")
    rknn_unknown = init_rknn_runtime("unknown_soc.rknn", rknn_cls=no_all_cls)
    assert rknn_unknown.init_calls == [((), {"core_mask": 0})]


def test_rk3576_guardrails_including_int_all(monkeypatch):
    fake_cls, _ = _make_fake_rknn_cls()
    monkeypatch.delenv("RKNN_CORE_MASK", raising=False)

    assert resolve_rknn_core_mask(fake_cls, core_mask="auto", soc="rk3576") == (0, "auto")
    assert resolve_rknn_core_mask(fake_cls, core_mask="0", soc="rk3576") == (1, "0")
    assert resolve_rknn_core_mask(fake_cls, core_mask="1", soc="rk3576") == (2, "1")
    assert resolve_rknn_core_mask(fake_cls, core_mask="0_1", soc="rk3576") == (3, "0_1")
    assert resolve_rknn_core_mask(fake_cls, core_mask="01", soc="rk3576") == (3, "0_1")
    assert resolve_rknn_core_mask(fake_cls, core_mask="all", soc="rk3576") == (3, "0_1")
    assert resolve_rknn_core_mask(fake_cls, core_mask=3, soc="rk3576") == (3, "0_1")
    # M1: SDK NPU_CORE_ALL (65535) maps to 2-core NPU_CORE_0_1 (3) on rk3576
    assert resolve_rknn_core_mask(fake_cls, core_mask=65535, soc="rk3576") == (3, "0_1")

    for bad in ("2", "0_1_2", "012", 4, 7, 5, 6, -1, 8, 65534, 65536, "invalid", ""):
        with pytest.raises(ValueError):
            resolve_rknn_core_mask(fake_cls, core_mask=bad, soc="rk3576")


def test_rv1126b_guardrails_including_int_all(monkeypatch):
    fake_cls, instances = _make_fake_rknn_cls()
    _install_fake_rknnlite(monkeypatch, fake_cls)
    monkeypatch.delenv("RKNN_CORE_MASK", raising=False)
    monkeypatch.setenv("RK_SOC", "rv1126b")

    assert resolve_rknn_core_mask(fake_cls) == (None, "single-core")
    assert resolve_rknn_core_mask(fake_cls, core_mask="auto") == (None, "single-core")
    assert resolve_rknn_core_mask(fake_cls, core_mask="0") == (None, "single-core")

    for bad in ("1", "2", "0_1", "01", "0_1_2", "012", "all", 2, 3, 4, 7, 65535):
        with pytest.raises(ValueError):
            resolve_rknn_core_mask(fake_cls, core_mask=bad)

    init_rknn_runtime("model.rknn")
    assert len(instances) == 1
    assert instances[0].init_calls == [((), {})]


@pytest.mark.parametrize("bad_val", [True, False, np.bool_(True), 5, 6, -1, 8, 99, 65534, 65536, 1.5, "foo", ""])
def test_invalid_core_masks_rejected_with_format_hint(bad_val):
    fake_cls, _ = _make_fake_rknn_cls()
    with pytest.raises(ValueError) as exc_info:
        resolve_rknn_core_mask(fake_cls, core_mask=bad_val, soc="rk3588")
    msg = str(exc_info.value)
    assert "65535=ALL" in msg and "YAML" in msg


def test_yaml_quoted_vs_unquoted_npu_core_mask_mapping():
    """m1 regression: verify exact behavior from real yaml.safe_load() text."""
    fake_cls, _ = _make_fake_rknn_cls()

    cfg_quoted_0 = yaml.safe_load('npu_core_mask: "0"\n')
    cfg_quoted_0_1 = yaml.safe_load('npu_core_mask: "0_1"\n')
    cfg_quoted_all = yaml.safe_load('npu_core_mask: "all"\n')
    cfg_bare_0 = yaml.safe_load("npu_core_mask: 0\n")
    cfg_bare_1 = yaml.safe_load("npu_core_mask: 1\n")
    cfg_bare_all_int = yaml.safe_load("npu_core_mask: 65535\n")

    assert resolve_rknn_core_mask(fake_cls, core_mask=cfg_quoted_0["npu_core_mask"], soc="rk3588") == (1, "0")
    assert resolve_rknn_core_mask(fake_cls, core_mask=cfg_quoted_0_1["npu_core_mask"], soc="rk3588") == (3, "0_1")
    assert resolve_rknn_core_mask(fake_cls, core_mask=cfg_quoted_all["npu_core_mask"], soc="rk3576") == (3, "0_1")
    assert resolve_rknn_core_mask(fake_cls, core_mask=cfg_bare_0["npu_core_mask"], soc="rk3588") == (0, "auto")
    assert resolve_rknn_core_mask(fake_cls, core_mask=cfg_bare_1["npu_core_mask"], soc="rk3588") == (1, "0")
    assert resolve_rknn_core_mask(fake_cls, core_mask=cfg_bare_all_int["npu_core_mask"], soc="rk3588") == (65535, "all")


def test_init_rknn_runtime_releases_on_failure_and_preserves_original_error(monkeypatch):
    monkeypatch.delenv("RKNN_CORE_MASK", raising=False)
    monkeypatch.setenv("RK_SOC", "rk3588")

    cls_load_fail, inst_load_fail = _make_fake_rknn_cls(load_ret=-1)
    with pytest.raises(RuntimeError, match="load_rknn failed"):
        init_rknn_runtime("bad.rknn", rknn_cls=cls_load_fail)
    assert len(inst_load_fail) == 1
    assert inst_load_fail[0].released == 1

    cls_init_fail, inst_init_fail = _make_fake_rknn_cls(init_ret=-2)
    with pytest.raises(RuntimeError, match="init_runtime failed"):
        init_rknn_runtime("bad_init.rknn", rknn_cls=cls_init_fail)
    assert len(inst_init_fail) == 1
    assert inst_init_fail[0].released == 1

    # Double-failure: load_rknn raises OSError AND release() raises RuntimeError -> original OSError preserved
    cls_double, inst_double = _make_fake_rknn_cls(
        load_exc=OSError("missing rknn file"),
        release_exc=RuntimeError("release boom"),
    )
    with pytest.raises(OSError, match="missing rknn file"):
        init_rknn_runtime("double.rknn", rknn_cls=cls_double)
    assert len(inst_double) == 1
    assert inst_double[0].released == 1


def test_rknn_yolo_and_clip_logging_config_passthrough_and_independent_nhwc_u8(tmp_path, monkeypatch, capsys):
    fake_cls, instances = _make_fake_rknn_cls()
    _install_fake_rknnlite(monkeypatch, fake_cls)
    monkeypatch.delenv("RKNN_CORE_MASK", raising=False)
    monkeypatch.setenv("RK_SOC", "rk3576")

    yolo_path = tmp_path / "yolo.rknn"
    clip_path = tmp_path / "clip.rknn"
    yolo_path.write_bytes(b"rknn")
    clip_path.write_bytes(b"rknn")

    det_default = RknnYoloDetector(str(yolo_path))
    assert instances[-1].init_calls == [((), {"core_mask": fake_cls.NPU_CORE_AUTO})]
    out = capsys.readouterr().out
    assert f"[rknn] loaded {yolo_path} core_mask=auto(0) soc=rk3576" in out
    det_default.close()

    cfg = {
        "model_path": str(yolo_path),
        "clip_model_path": str(clip_path),
        "input_size": 640,
        "conf_threshold": 0.35,
        "nms_threshold": 0.45,
        "npu_core_mask": "1",
    }
    ui_det = ui_server._make_detector("rknn", cfg)
    assert instances[-1].init_calls == [((), {"core_mask": fake_cls.NPU_CORE_1})]
    ui_clip = ui_server._make_clip_classifier("rknn", str(clip_path), core_mask=cfg.get("npu_core_mask"))
    assert instances[-1].init_calls == [((), {"core_mask": fake_cls.NPU_CORE_1})]
    assert isinstance(ui_clip, RknnClipClassifier)
    ui_det.close()

    run_det = run_cli._make_detector("rknn", cfg)
    assert instances[-1].init_calls == [((), {"core_mask": fake_cls.NPU_CORE_1})]
    run_clip = run_cli._make_clip_classifier("rknn", str(clip_path), core_mask=cfg.get("npu_core_mask"))
    assert instances[-1].init_calls == [((), {"core_mask": fake_cls.NPU_CORE_1})]
    run_det.close()
    run_clip.close()

    # Independently hand-built expected (1, 224, 224, 24) uint8 tensor (no reuse of production stacker)
    frames = []
    expected_nhwc = np.empty((1, 224, 224, 24), dtype=np.uint8)
    for i in range(8):
        r, g, b = (i * 25 + 10) % 256, (i * 19 + 40) % 256, (i * 13 + 90) % 256
        frame = np.empty((720, 1280, 3), dtype=np.uint8)
        frame[..., 0] = r
        frame[..., 1] = g
        frame[..., 2] = b
        frames.append(frame)
        expected_nhwc[0, :, :, i * 3 + 0] = r
        expected_nhwc[0, :, :, i * 3 + 1] = g
        expected_nhwc[0, :, :, i * 3 + 2] = b

    buf = ClipFrameBuffer(maxlen=8, size=224)
    for f in frames:
        buf.push(f)

    expected_prob = math.exp(2.4) / (math.exp(0.1) + math.exp(2.4))
    crop = (40.0, 20.0, 500.0, 300.0)
    prob_seq = ui_clip.predict_prob(frames_rgb=frames, crop_xyxy=crop)
    prob_buf = ui_clip.predict_prob(frames_rgb=buf, crop_xyxy=crop)
    np.testing.assert_allclose(prob_seq, expected_prob, atol=1e-6)
    np.testing.assert_allclose(prob_buf, expected_prob, atol=1e-6)

    rknn_inst = ui_clip.rknn
    assert len(rknn_inst.inference_calls) == 2
    for inputs, data_format in rknn_inst.inference_calls:
        assert data_format == "nhwc"
        assert len(inputs) == 1
        blob = inputs[0]
        assert blob.shape == (1, 224, 224, 24)
        assert blob.dtype == np.uint8
        assert blob.flags["C_CONTIGUOUS"]
        assert np.array_equal(blob, expected_nhwc)
    ui_clip.close()
