"""What is checked before the service starts, and how the settings reach their users."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from backends.pipeline import make_clip_classifier
from tools import export_model
import ui.server as ui_server

SHIPPED = Path(__file__).resolve().parents[1] / "model_specs" / "violence_clip_mbv3.json"


def _settings(path: Path, **inputs) -> None:
    data = json.loads(SHIPPED.read_text())
    data["input"].update(inputs)
    path.write_text(json.dumps(data))


@pytest.fixture
def onnx_model(tmp_path):
    """A real ONNX model with the (1, 24, 224, 224) -> (1, 2) interface."""
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    graph = h.make_graph(
        [h.make_node("GlobalAveragePool", ["input"], ["pool"]), h.make_node("Flatten", ["pool"], ["flat"]),
         h.make_node("MatMul", ["flat", "w"], ["logits"])],
        "clip",
        [h.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 24, 224, 224])],
        [h.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 2])],
        [onnx.numpy_helper.from_array(np.ones((24, 2), np.float32), "w")],
    )
    path = tmp_path / "m.onnx"
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), str(path))
    return path


def test_matching_settings_start(onnx_model):
    _settings(onnx_model.with_suffix(".json"))
    assert make_clip_classifier("onnx", str(onnx_model)).spec.frames == 8


@pytest.mark.parametrize("wrong", [{"frames": 16}, {"size": 256}])
def test_settings_that_do_not_fit_the_model_stop_the_start(onnx_model, wrong):
    _settings(onnx_model.with_suffix(".json"), **wrong)
    with pytest.raises(RuntimeError, match="m.onnx does not accept the input described in .*m.json"):
        make_clip_classifier("onnx", str(onnx_model))


def _board(tmp_path, clip_model) -> list[str]:
    board = tmp_path / "board.yaml"
    board.write_text(f"device_id: d\nstream_id: s\nbackend: onnx\nmodel_path: /x.onnx\nclip_model_path: {clip_model}\n")
    return ["server.py", "--board", str(board), "--source", "demo=demo.mp4", "--mqtt", "none"]


def test_settings_are_checked_before_the_detector_loads(tmp_path, monkeypatch):
    (tmp_path / "m.onnx").write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", _board(tmp_path, tmp_path / "m.onnx"))
    monkeypatch.setattr(ui_server, "make_detector", lambda *_: pytest.fail("detector loaded first"))
    with pytest.raises(FileNotFoundError, match="m.json"):
        ui_server.main()


def test_service_samples_video_at_the_interval_of_the_model(tmp_path, monkeypatch, spec):
    clf = types.SimpleNamespace(spec=dataclasses.replace(spec, interval_s=0.35))
    started, sampled = {}, []
    monkeypatch.setattr(sys, "argv", _board(tmp_path, "/m.onnx"))
    monkeypatch.setattr(ui_server, "make_detector", lambda *_: None)
    monkeypatch.setattr(ui_server, "make_clip_classifier", lambda *_a, **_k: clf)
    monkeypatch.setattr(ui_server, "run_showcase", lambda **kwargs: started.update(kwargs))
    monkeypatch.setattr(ui_server, "iter_samples", lambda *args: sampled.append(args))
    ui_server.main()
    started["frame_iter_fn"]("rtsp://cam/1")
    assert sampled == [("rtsp://cam/1", 0.35)]


@pytest.mark.parametrize("with_spec", [True, False])
def test_rknn_export_bakes_in_the_normalization_of_the_model(tmp_path, monkeypatch, with_spec):
    calls = {}

    class _Rknn:
        def config(self, **kwargs):
            calls.update(kwargs)

        def release(self):
            pass

        load_onnx = build = export_rknn = lambda *_a, **_k: 0

    monkeypatch.setitem(sys.modules, "rknn", types.ModuleType("rknn"))
    monkeypatch.setitem(sys.modules, "rknn.api", types.SimpleNamespace(RKNN=_Rknn))
    _settings(tmp_path / "m.json", frames=2, mean=[1, 2, 3], std=[4, 5, 6])
    argv = ["export_model.py", "--weights", str(tmp_path / "m.onnx"), "--platform", "rk3588"]
    monkeypatch.setattr(sys, "argv", argv + (["--clip-spec", str(tmp_path / "m.json")] if with_spec else []))
    export_model.main()
    expected = ([[1, 2, 3] * 2], [[4, 5, 6] * 2]) if with_spec else ([[0, 0, 0]], [[255, 255, 255]])
    assert (calls["mean_values"], calls["std_values"]) == expected
    assert calls["target_platform"] == "rk3588"
