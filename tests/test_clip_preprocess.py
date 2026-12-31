"""Unit tests for clip preprocessing, ClipFrameBuffer, anti-aliasing, validation, and PIL fallback."""
from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from backends import clip_preprocess
from backends.clip_preprocess import (
    ClipFrameBuffer,
    _resize_rgb_fast,
    stack_clip_frames,
    stack_clip_frames_nhwc_u8,
)
from backends.onnx_clip import OnnxClipClassifier
from backends.rknn_clip import RknnClipClassifier
from backends.trt_clip import TrtClipClassifier
import ui.server as ui_server
from violence_core import DetectionBox


def _make_distinct_frames(h: int = 360, w: int = 640, count: int = 8) -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    frames: list[np.ndarray] = []
    for i in range(count):
        base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        base[:20, :20, 0] = (i * 31 + 10) % 256
        base[:20, :20, 1] = (i * 17 + 70) % 256
        base[:20, :20, 2] = (i * 13 + 150) % 256
        frames.append(base)
    return frames


def _make_quadrant_marker_frame(h: int, w: int) -> np.ndarray:
    """Create a spatially-varying image with distinct quadrant colors and a sharp inner marker."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mid_y, mid_x = h // 2, w // 2
    # Four distinct quadrants: TL=(220,20,20), TR=(20,220,20), BL=(20,20,220), BR=(220,220,20)
    img[:mid_y, :mid_x] = (220, 20, 20)
    img[:mid_y, mid_x:] = (20, 220, 20)
    img[mid_y:, :mid_x] = (20, 20, 220)
    img[mid_y:, mid_x:] = (220, 220, 20)
    # Sharp bright magenta marker patch in TL quadrant at [80:160, 120:200]
    img[80:160, 120:200] = (240, 10, 240)
    # Sharp bright cyan marker patch in BR quadrant
    img[mid_y + 40 : mid_y + 120, mid_x + 60 : mid_x + 140] = (10, 240, 240)
    return img


def _pil_reference_crop_resize(
    frame: np.ndarray,
    size: int,
    crop_xyxy: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Independent baseline mirroring pre-fix e2b48b1 crop + PIL BILINEAR resize."""
    h, w = frame.shape[:2]
    src = frame
    if crop_xyxy is not None:
        x1, y1, x2, y2 = crop_xyxy
        pw = (x2 - x1) * 0.15
        ph = (y2 - y1) * 0.15
        cx1 = max(0, int(round(x1 - pw)))
        cy1 = max(0, int(round(y1 - ph)))
        cx2 = min(w, int(round(x2 + pw)))
        cy2 = min(h, int(round(y2 + ph)))
        if cx2 > cx1 + 16 and cy2 > cy1 + 16:
            src = frame[cy1:cy2, cx1:cx2]
    return np.asarray(
        Image.fromarray(src).resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


@pytest.mark.parametrize("crop_xyxy", [None, (80.0, 40.0, 520.0, 310.0), (10.0, 10.0, 20.0, 20.0)])
def test_stack_nchw_f32_and_nhwc_u8_pixel_parity_and_channel_order(crop_xyxy):
    frames = _make_distinct_frames(h=540, w=960, count=8)
    originals = [f.copy() for f in frames]

    f32 = stack_clip_frames(frames, size=224, crop_xyxy=crop_xyxy)
    u8 = stack_clip_frames_nhwc_u8(frames, size=224, crop_xyxy=crop_xyxy)

    assert f32.shape == (1, 24, 224, 224)
    assert f32.dtype == np.float32
    assert f32.flags["C_CONTIGUOUS"]
    assert float(f32.min()) >= 0.0 and float(f32.max()) <= 1.0

    assert u8.shape == (1, 224, 224, 24)
    assert u8.dtype == np.uint8
    assert u8.flags["C_CONTIGUOUS"]

    f32_as_nhwc_255 = np.transpose(f32, (0, 2, 3, 1)) * np.float32(255.0)
    max_abs = float(np.max(np.abs(f32_as_nhwc_255 - u8.astype(np.float32))))
    assert max_abs == 0.0

    for orig, cur in zip(originals, frames):
        assert np.array_equal(orig, cur)


def test_channel_order_matches_f0_rgb_to_f7_rgb():
    frames = []
    for i in range(8):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[..., 0] = i * 10 + 1
        frame[..., 1] = i * 10 + 2
        frame[..., 2] = i * 10 + 3
        frames.append(frame)

    f32 = stack_clip_frames(frames, size=32)
    u8 = stack_clip_frames_nhwc_u8(frames, size=32)
    for i in range(8):
        assert int(u8[0, 0, 0, i * 3 + 0]) == i * 10 + 1
        assert int(u8[0, 0, 0, i * 3 + 1]) == i * 10 + 2
        assert int(u8[0, 0, 0, i * 3 + 2]) == i * 10 + 3
        np.testing.assert_allclose(f32[0, i * 3 + 0, 0, 0], (i * 10 + 1) / 255.0, atol=1e-6)
        np.testing.assert_allclose(f32[0, i * 3 + 1, 0, 0], (i * 10 + 2) / 255.0, atol=1e-6)
        np.testing.assert_allclose(f32[0, i * 3 + 2, 0, 0], (i * 10 + 3) / 255.0, atol=1e-6)


@pytest.mark.parametrize("bad_count", [0, 1, 7, 9])
def test_stack_invalid_frame_count_raises(bad_count):
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(bad_count)]
    with pytest.raises(ValueError, match="Expected 8 frames"):
        stack_clip_frames(frames)
    with pytest.raises(ValueError, match="Expected 8 frames"):
        stack_clip_frames_nhwc_u8(frames)


def test_invalid_size_and_maxlen_raise():
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(8)]
    with pytest.raises(ValueError):
        stack_clip_frames(frames, size=0)
    with pytest.raises(ValueError):
        stack_clip_frames_nhwc_u8(frames, size=-1)
    with pytest.raises(ValueError):
        ClipFrameBuffer(maxlen=0)
    with pytest.raises(ValueError):
        ClipFrameBuffer(maxlen=8, size=0)


@pytest.mark.parametrize(
    "bad_frame",
    [
        np.zeros((720, 1280, 1), dtype=np.uint8),
        np.zeros((720, 1280, 2), dtype=np.uint8),
        np.zeros((720, 1280, 4), dtype=np.uint8),
        np.zeros((720, 1280), dtype=np.uint8),
        np.zeros((0, 1280, 3), dtype=np.uint8),
        np.zeros((720, 0, 3), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
        [[[0, 0, 0]]],
    ],
)
def test_invalid_frame_rejected_without_polluting_buffer(bad_frame):
    buf = ClipFrameBuffer(maxlen=8, size=224)
    seed_frames = [np.full((64, 64, 3), i + 10, dtype=np.uint8) for i in range(3)]
    for f in seed_frames:
        buf.push(f)
    snapshot = [entry[0].copy() for entry in buf._frames]

    with pytest.raises(ValueError):
        buf.push(bad_frame)  # type: ignore[arg-type]

    # Buffer length and contents must remain completely unchanged on rejected push
    assert len(buf) == 3
    assert [entry[0].tolist() for entry in buf._frames] == [s.tolist() for s in snapshot]

    # Sequence entrypoints also reject bad frames
    seq = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(7)] + [bad_frame]
    with pytest.raises(ValueError):
        stack_clip_frames(seq)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        stack_clip_frames_nhwc_u8(seq)  # type: ignore[arg-type]


@pytest.mark.parametrize("res", [(720, 1280), (1080, 1920)])
def test_small_target_crop_preserves_full_resolution_detail(res):
    """Codex M3 regression: 20x20 striped target on 720p/1080p must keep full-res peak & low MAE."""
    h, w = res
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[100:120:2, 100:120] = 255
    crop = (100.0, 100.0, 120.0, 120.0)

    frames = [frame for _ in range(8)]
    buf = ClipFrameBuffer(maxlen=8, size=224)
    for f in frames:
        buf.push(f)

    u8_buf = buf.stack_nhwc_u8(crop_xyxy=crop)
    f32_buf = buf.stack_nchw_f32(crop_xyxy=crop)
    u8_direct = stack_clip_frames_nhwc_u8(frames, size=224, crop_xyxy=crop)
    pil_ref = _pil_reference_crop_resize(frame, 224, crop)

    # Exact match with direct original-frame crop (no pre-downsampling blur)
    assert np.array_equal(u8_buf, u8_direct)
    assert float(np.max(np.abs(np.transpose(f32_buf, (0, 2, 3, 1)) * np.float32(255.0) - u8_buf.astype(np.float32)))) == 0.0

    # Peak intensity preserved (254-255, NOT ~128) and MAE vs PIL baseline is tiny (NOT 43/52)
    f0 = u8_buf[0, :, :, 0:3]
    assert int(f0.max()) >= 250
    mae_vs_pil = float(np.mean(np.abs(f0.astype(np.float32) - pil_ref.astype(np.float32))))
    assert mae_vs_pil < 10.0, f"Unexpectedly high MAE vs PIL baseline: {mae_vs_pil:.2f}"


@pytest.mark.parametrize("res", [(720, 1280), (1080, 1920)])
def test_spatially_varying_crops_and_fallbacks_hit_exact_regions(res):
    """Independent spatial-marker verification for small crop, large crop, and full-frame fallback."""
    h, w = res
    marker = _make_quadrant_marker_frame(h, w)
    buf = ClipFrameBuffer(maxlen=8, size=224)
    for _ in range(8):
        buf.push(marker)

    if clip_preprocess.cv2 is not None:
        # 1-level half_frame cache only (never multi-level pyrDown at push time)
        orig, half, oh, ow = buf._frames[0]
        assert orig.shape == (h, w, 3) and (oh, ow) == (h, w)
        assert half is not None and half.shape == ((h + 1) // 2, (w + 1) // 2, 3)

    # 1) Small crop around magenta marker in TL quadrant -> center of output MUST be magenta
    small_crop = (120.0, 80.0, 200.0, 160.0)
    u8_small = buf.stack_nhwc_u8(crop_xyxy=small_crop)[0, :, :, 0:3]
    center_rgb = u8_small[112, 112]
    assert int(center_rgb[0]) > 200 and int(center_rgb[1]) < 40 and int(center_rgb[2]) > 200
    pil_small = _pil_reference_crop_resize(marker, 224, small_crop)
    assert float(np.mean(np.abs(u8_small.astype(np.float32) - pil_small.astype(np.float32)))) < 8.0

    # 2) Large crop spanning right half (TR green + BR yellow) -> left/right/top/bottom match TR+BR only
    large_crop = (float(w // 2 + 20), 20.0, float(w - 20), float(h - 20))
    u8_large = buf.stack_nhwc_u8(crop_xyxy=large_crop)[0, :, :, 0:3]
    # Top-right inside crop is TR green (20,220,20); bottom-right inside crop is BR yellow (220,220,20)
    assert int(u8_large[20, 180, 1]) > 180 and int(u8_large[20, 180, 0]) < 60
    assert int(u8_large[200, 180, 0]) > 180 and int(u8_large[200, 180, 1]) > 180 and int(u8_large[200, 180, 2]) < 60

    # 3) Tiny (<=16px), inverted, and out-of-bounds crops MUST fall back to FULL frame (all 4 quadrants present)
    for fallback_crop in [
        None,
        (100.0, 100.0, 110.0, 110.0),
        (500.0, 500.0, 400.0, 400.0),
        (w + 100.0, h + 100.0, w + 200.0, h + 200.0),
    ]:
        u8_full = buf.stack_nhwc_u8(crop_xyxy=fallback_crop)[0, :, :, 0:3]
        # TL red, TR green, BL blue, BR yellow
        assert int(u8_full[10, 10, 0]) > 180 and int(u8_full[10, 10, 1]) < 60
        assert int(u8_full[10, 210, 1]) > 180 and int(u8_full[10, 210, 0]) < 60
        assert int(u8_full[210, 10, 2]) > 180 and int(u8_full[210, 10, 0]) < 60
        assert int(u8_full[210, 210, 0]) > 180 and int(u8_full[210, 210, 1]) > 180 and int(u8_full[210, 210, 2]) < 60


def test_clip_frame_buffer_eviction_clear_and_heterogeneous_resolutions():
    buf = ClipFrameBuffer(maxlen=8, size=224)
    assert len(buf) == 0
    assert buf.ready is False
    with pytest.raises(ValueError, match="Expected 8 frames"):
        buf.stack_nchw_f32()
    with pytest.raises(ValueError, match="Expected 8 frames"):
        buf.stack_nhwc_u8()

    # Push 10 frames (frames 0,1 evicted; frames 2..9 kept)
    for i in range(10):
        buf.push(np.full((720, 1280, 3), (i * 23) % 256, dtype=np.uint8))
    assert len(buf) == 8 and buf.ready is True
    u8 = buf.stack_nhwc_u8()
    assert int(u8[0, 0, 0, 0]) == (2 * 23) % 256
    assert int(u8[0, 0, 0, 7 * 3]) == (9 * 23) % 256

    buf.clear()
    assert len(buf) == 0 and buf.ready is False
    with pytest.raises(ValueError):
        buf.stack_nhwc_u8()

    # Heterogeneous resolutions (720p + 1080p + 240p) with parity check
    for i in range(4):
        buf.push(np.full((720, 1280, 3), 20 + i, dtype=np.uint8))
    for i in range(2):
        buf.push(np.full((1080, 1920, 3), 80 + i, dtype=np.uint8))
    for i in range(2):
        buf.push(np.full((240, 320, 3), 160 + i, dtype=np.uint8))

    f32 = buf.stack_nchw_f32(crop_xyxy=(50.0, 50.0, 280.0, 210.0))
    u8_mix = buf.stack_nhwc_u8(crop_xyxy=(50.0, 50.0, 280.0, 210.0))
    assert f32.shape == (1, 24, 224, 224) and u8_mix.shape == (1, 224, 224, 24)
    assert float(np.max(np.abs(np.transpose(f32, (0, 2, 3, 1)) * np.float32(255.0) - u8_mix.astype(np.float32)))) == 0.0


@pytest.mark.skipif(clip_preprocess.cv2 is None, reason="cv2 not installed in this environment")
def test_anti_aliasing_mae_beats_raw_inter_linear():
    cv2 = clip_preprocess.cv2
    assert cv2 is not None
    yy, xx = np.indices((720, 1280))
    pattern = (((xx // 2) + (yy // 2)) % 2 * 255).astype(np.uint8)
    frame = np.stack([pattern, 255 - pattern, ((xx + yy) % 2 * 255).astype(np.uint8)], axis=-1)

    pil_ref = _pil_reference_crop_resize(frame, 224, None).astype(np.float32)
    fast_out = _resize_rgb_fast(frame, 224).astype(np.float32)
    raw_lin = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    mae_fast = float(np.mean(np.abs(fast_out - pil_ref)))
    mae_raw = float(np.mean(np.abs(raw_lin - pil_ref)))
    assert mae_fast < mae_raw * 0.5, f"Expected pyrDown+LINEAR MAE ({mae_fast:.2f}) << raw LINEAR ({mae_raw:.2f})"


def test_cv2_none_pil_fallback(monkeypatch):
    monkeypatch.setattr(clip_preprocess, "cv2", None)

    frames = _make_distinct_frames(h=480, w=640, count=8)
    crop = (60.0, 40.0, 500.0, 420.0)

    f32 = stack_clip_frames(frames, size=224, crop_xyxy=crop)
    u8 = stack_clip_frames_nhwc_u8(frames, size=224, crop_xyxy=crop)

    assert f32.shape == (1, 24, 224, 224)
    assert u8.shape == (1, 224, 224, 24)
    max_abs = float(np.max(np.abs(np.transpose(f32, (0, 2, 3, 1)) * np.float32(255.0) - u8.astype(np.float32))))
    assert max_abs == 0.0

    ref0 = _pil_reference_crop_resize(frames[0], 224, crop)
    assert np.array_equal(u8[0, :, :, 0:3], ref0)

    buf = ClipFrameBuffer(maxlen=8, size=224)
    for f in frames:
        buf.push(f)
    assert np.array_equal(buf.stack_nhwc_u8(crop_xyxy=crop), u8)
    assert np.array_equal(buf.stack_nchw_f32(crop_xyxy=crop), f32)


def test_all_three_clip_classifiers_preserve_frames_rgb_kwarg_and_accept_buffer():
    """M2 regression: verify predict_prob(frames_rgb=..., crop_xyxy=...) across ONNX, TRT, and RKNN."""
    frames = _make_distinct_frames(h=720, w=1280, count=8)
    crop = (100.0, 80.0, 300.0, 280.0)
    buf = ClipFrameBuffer(maxlen=8, size=224)
    for f in frames:
        buf.push(f)

    # 1) OnnxClipClassifier
    onnx_inputs: list[np.ndarray] = []

    class _FakeSession:
        def run(self, _outputs, feed):
            onnx_inputs.append(next(iter(feed.values())).copy())
            return [np.array([[0.0, 3.0]], dtype=np.float32)]

    onnx_clf = object.__new__(OnnxClipClassifier)
    onnx_clf.session = _FakeSession()
    onnx_clf.input_name = "input"
    onnx_clf.input_size = 224

    p1 = onnx_clf.predict_prob(frames_rgb=frames, crop_xyxy=crop)
    p2 = onnx_clf.predict_prob(frames_rgb=buf, crop_xyxy=crop)
    np.testing.assert_allclose(p1, 1.0 / (1.0 + np.exp(-3.0)), atol=1e-6)
    np.testing.assert_allclose(p2, p1, atol=1e-6)
    assert np.array_equal(onnx_inputs[0], onnx_inputs[1])

    # 2) TrtClipClassifier
    trt_inputs: list[np.ndarray] = []

    class _FakeCuda:
        def memcpy_async(self, *_args):
            pass

        def synchronize(self, _stream):
            pass

    class _FakeCtx:
        def execute_async_v3(self, stream_handle):
            trt_inputs.append(trt_clf.h_in.copy())

    class _FakeStream:
        value = 1

    trt_clf = object.__new__(TrtClipClassifier)
    trt_clf.cu = _FakeCuda()
    trt_clf.stream = _FakeStream()
    trt_clf.context = _FakeCtx()
    trt_clf.d_in_ptr = 0
    trt_clf.h_in_ptr = 0
    trt_clf.d_out_ptr = 0
    trt_clf.h_out_ptr = 0
    trt_clf.in_bytes = 24 * 224 * 224 * 4
    trt_clf.out_bytes = 8
    trt_clf.h_in = np.zeros((1, 24, 224, 224), dtype=np.float32)
    trt_clf.h_out = np.array([[0.0, 2.5]], dtype=np.float32)
    trt_clf.input_size = 224

    t1 = trt_clf.predict_prob(frames_rgb=frames, crop_xyxy=crop)
    t2 = trt_clf.predict_prob(frames_rgb=buf, crop_xyxy=crop)
    np.testing.assert_allclose(t1, 1.0 / (1.0 + np.exp(-2.5)), atol=1e-6)
    np.testing.assert_allclose(t2, t1, atol=1e-6)
    assert np.array_equal(trt_inputs[0], trt_inputs[1])

    # 3) RknnClipClassifier
    rknn_inputs: list[np.ndarray] = []

    class _FakeRknn:
        def inference(self, inputs, data_format=None):
            assert data_format == "nhwc"
            rknn_inputs.append(inputs[0].copy())
            return [np.array([[0.5, 2.5]], dtype=np.float32)]

    rknn_clf = object.__new__(RknnClipClassifier)
    rknn_clf.rknn = _FakeRknn()
    rknn_clf.input_size = 224

    r1 = rknn_clf.predict_prob(frames_rgb=frames, crop_xyxy=crop)
    r2 = rknn_clf.predict_prob(frames_rgb=buf, crop_xyxy=crop)
    np.testing.assert_allclose(r1, 1.0 / (1.0 + np.exp(-2.0)), atol=1e-6)
    np.testing.assert_allclose(r2, r1, atol=1e-6)
    assert rknn_inputs[0].dtype == np.uint8 and rknn_inputs[0].shape == (1, 224, 224, 24)
    assert np.array_equal(rknn_inputs[0], rknn_inputs[1])


def test_ui_server_step_reset_clears_buffer_without_cross_stream_leakage():
    """Verify real ui/server.py step callback clears ClipFrameBuffer on reset=True."""
    seen_windows: list[list[int]] = []

    class _FakeDet:
        def detect(self, _frame):
            return [
                DetectionBox(0, "person", 0.9, 100, 100, 220, 340),
                DetectionBox(0, "person", 0.9, 180, 100, 300, 340),
            ]

    class _FakeClip:
        input_size = 224

        def predict_prob(self, frames_rgb, crop_xyxy=None):
            blob = frames_rgb.stack_nhwc_u8(crop_xyxy=crop_xyxy)
            seen_windows.append([int(blob[0, 112, 112, i * 3]) for i in range(8)])
            return 0.88

    cfg = {
        "device_id": "test-dev",
        "stream_id": "cam-1",
        "analyzer": {"window_size": 10, "min_hits": 6, "max_dist_pct": 35.0},
    }
    step = ui_server._build_step_fn(cfg, _FakeDet(), _FakeClip(), publisher=None)

    # Stream A: 8 frames of value 21 -> classifier invoked ONLY on 8th frame with all 21s
    for i in range(8):
        step(np.full((720, 1280, 3), 21, dtype=np.uint8), ts_s=i * 0.2, reset=(i == 0))
    assert seen_windows == [[21] * 8]

    # Switch to Stream B (reset=True): frames 1..7 must NOT invoke classifier; frame 8 has all 99s
    for i in range(7):
        step(np.full((720, 1280, 3), 99, dtype=np.uint8), ts_s=i * 0.2, reset=(i == 0))
    assert len(seen_windows) == 1
    step(np.full((720, 1280, 3), 99, dtype=np.uint8), ts_s=1.4, reset=False)
    assert seen_windows == [[21] * 8, [99] * 8]
