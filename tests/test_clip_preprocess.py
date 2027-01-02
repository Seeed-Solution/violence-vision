"""Model settings file, frame preparation, tensor layouts and the clip buffer."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

from backends.clip_preprocess import ClipBuffer, clip_to_nchw_f32, clip_to_nhwc_u8, prepare_frame
from backends.onnx_clip import OnnxClipClassifier
from backends.pipeline import make_clip_classifier
from backends.trt_clip import TrtClipClassifier
from backends.trt_yolo import ensure_engine
from violence_core.model_spec import load_spec, load_spec_for, spec_path_for

SHIPPED = Path(__file__).resolve().parents[1] / "model_specs" / "violence_clip_mbv3.json"


def _clip(spec):
    return np.random.default_rng(1).integers(0, 256, (spec.frames, spec.size, spec.size, 3), np.uint8)


def test_layouts_agree_and_keep_channel_order(spec):
    clip = _clip(spec)
    f32, u8 = clip_to_nchw_f32(clip, spec), clip_to_nhwc_u8(clip, spec)
    assert f32.shape == (1, 24, 224, 224) and f32.dtype == np.float32 and f32.flags["C_CONTIGUOUS"]
    assert u8.shape == (1, 224, 224, 24) and u8.dtype == np.uint8 and u8.flags["C_CONTIGUOUS"]
    for t in range(8):
        for c in range(3):
            assert np.array_equal(u8[0, :, :, t * 3 + c], clip[t, :, :, c])
    np.testing.assert_allclose(f32[0].transpose(1, 2, 0), u8[0] / 255.0, atol=1e-6)


def test_normalization_comes_from_the_model_file(spec):
    spec = dataclasses.replace(spec, mean=(10.0, 20.0, 30.0), std=(2.0, 4.0, 5.0))
    clip = np.full((8, 224, 224, 3), 110, np.uint8)
    assert clip_to_nchw_f32(clip, spec)[0, :3, 0, 0].tolist() == [50.0, 22.5, 16.0]


def test_resize_modes(spec):
    frame = np.full((100, 200, 3), 250, np.uint8)
    assert (prepare_frame(frame, spec) == 250).all()
    boxed = prepare_frame(frame, dataclasses.replace(spec, resize="letterbox"))
    assert boxed.shape == (224, 224, 3)
    assert (boxed[:56] == 114).all() and (boxed[56:168] == 250).all() and (boxed[168:] == 114).all()


@pytest.mark.parametrize(
    "bad", [None, [1, 2], np.zeros((10, 10), np.uint8), np.zeros((0, 10, 3), np.uint8), np.zeros((9, 9, 3), np.float32)]
)
def test_bad_frame_is_rejected_and_not_buffered(spec, bad):
    buf = ClipBuffer(spec)
    with pytest.raises(ValueError):
        buf.push(bad, 0.0)
    assert not buf._frames and not buf._times


def test_wrong_clip_shape_is_rejected(spec):
    with pytest.raises(ValueError, match="Expected uint8 clip"):
        clip_to_nchw_f32(_clip(spec)[:7], spec)


@pytest.mark.parametrize("jump", [0.9, -3.0, 0.0])
def test_buffer_starts_over_after_a_gap_or_rewind(spec, scene, jump):
    buf = ClipBuffer(spec)
    for i in range(8):
        buf.push(scene(i), i * 0.2)
    assert buf.ready and buf.start_s == 0.0
    buf.push(scene(8), 1.4 + jump)
    assert not buf.ready
    for i in range(1, 8):
        buf.push(scene(i), 1.4 + jump + i * 0.2)
    assert buf.ready


def test_every_format_of_a_model_uses_one_settings_file(tmp_path):
    names = ("m_v2.1.onnx", "m_v2.1.engine", "m_v2.1.rk3588.rknn", "m_v2.1.rk3576.rknn")
    assert {spec_path_for(tmp_path / n).name for n in names} == {"m_v2.1.json"}
    with pytest.raises(FileNotFoundError, match="m_v2.1.json"):
        load_spec_for(tmp_path / names[0])


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("input", "view", "person_crop"),
        ("input", "resize", "nearest"),
        ("input", "interval_s", 0),
        ("input", "interval_s", float("inf")),
        ("input", "interval_s", float("nan")),
        ("input", "mean", [0, 0, float("nan")]),
        ("input", "frames", 8.0),
        ("input", "typo", 1),
        ("decision", "min_hits", 11),
        ("decision", "require_close_interaction", "false"),
        ("decision", "require_close_interaction", 0),
        ("decision", "require_close_interaction", None),
        ("decision", "min_fight_confidence", 90),
    ],
)
def test_unsupported_settings_fail_at_load(tmp_path, section, key, value):
    data = json.loads(SHIPPED.read_text())
    data[section][key] = value
    path = tmp_path / "m.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="m.json"):
        load_spec(path)


@pytest.mark.parametrize("text", ["", '{"schema": "violence.clip-', "[]", '{"schema": "violence.clip-model/1"}'])
def test_broken_settings_file_is_named_in_the_error(tmp_path, text):
    path = tmp_path / "m.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="m.json"):
        load_spec(path)


def test_configured_but_missing_clip_model_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="clip model"):
        make_clip_classifier("onnx", str(tmp_path / "m.onnx"))
    assert make_clip_classifier("onnx", None) is None


def test_onnx_and_tensorrt_classifiers_feed_the_same_tensor(spec):
    clip, seen = _clip(spec), []

    class _Session:
        def run(self, _outputs, feed):
            seen.append(feed["input"])
            return [np.array([[0.0, 3.0]], np.float32)]

    onnx_clf = object.__new__(OnnxClipClassifier)
    onnx_clf.spec, onnx_clf.session, onnx_clf.input_name = spec, _Session(), "input"

    trt_clf = object.__new__(TrtClipClassifier)
    trt_clf.spec = spec
    trt_clf.cu = type("Cu", (), {"memcpy_async": lambda *_: None, "synchronize": lambda *_: None})()
    trt_clf.stream = type("S", (), {"value": 1})()
    trt_clf.context = type("C", (), {"execute_async_v3": lambda _s, stream_handle: seen.append(trt_clf.h_in.copy())})()
    trt_clf.d_in_ptr = trt_clf.h_in_ptr = trt_clf.d_out_ptr = trt_clf.h_out_ptr = 0
    trt_clf.in_bytes, trt_clf.out_bytes = 24 * 224 * 224 * 4, 8
    trt_clf.h_in = np.zeros((1, 24, 224, 224), np.float32)
    trt_clf.h_out = np.array([[0.0, 3.0]], np.float32)

    expected = 1.0 / (1.0 + np.exp(-3.0))
    assert onnx_clf.predict_prob(clip) == pytest.approx(expected, abs=1e-6)
    assert trt_clf.predict_prob(clip) == pytest.approx(expected, abs=1e-6)
    assert np.array_equal(seen[0], seen[1])


def test_replaced_onnx_is_not_shadowed_by_an_old_engine(tmp_path, monkeypatch):
    engine, onnx = tmp_path / "m.engine", tmp_path / "m.onnx"
    engine.write_bytes(b"old")
    assert ensure_engine(str(engine)) == str(engine)
    onnx.write_bytes(b"new")
    os.utime(engine, (1, 1))
    monkeypatch.setitem(__import__("sys").modules, "tensorrt", None)
    with pytest.raises(ImportError):  # reached the build step
        ensure_engine(str(engine))
