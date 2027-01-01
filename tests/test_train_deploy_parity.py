"""Training and deployment must build the same model input from the same video."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from backends import sources
from backends.clip_preprocess import clip_to_nchw_f32, clip_to_nhwc_u8, sample_video
from backends.pipeline import ViolencePipeline
import ui.server as ui_server
from violence_core import DetectionBox

CFG = {"device_id": "d", "stream_id": "s", "analyzer": {"max_dist_pct": 35.0}}


class _TwoPeople:
    def detect(self, _frame):
        return [DetectionBox(0, "person", 0.9, 100, 100, 180, 300), DetectionBox(0, "person", 0.9, 150, 100, 230, 300)]


class _Recorder:
    """Stands in for the accelerator: keeps what the deployed code would send to it."""

    def __init__(self, spec):
        self.spec, self.clips = spec, []

    def predict_prob(self, clip):
        self.clips.append(clip)
        return 0.0


def _deployed_clips(spec, samples):
    recorder = _Recorder(spec)
    step = ui_server._build_step_fn(ViolencePipeline(CFG, _TwoPeople(), recorder))
    for i, (frame, ts_s, behind) in enumerate(samples):
        step(frame, ts_s, i == 0, behind)
    return recorder.clips


@pytest.fixture(params=[15, 24, 25, 30])
def video(request, tmp_path, scene):
    path = str(tmp_path / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), request.param, (640, 360))
    for i in range(3 * request.param):
        writer.write(scene(i)[:, :, ::-1])
    writer.release()
    return path


def _assert_same_inputs(spec, trained, deployed):
    assert len(trained) == 15  # 3 s at 5 fps
    assert len(deployed) == 15 - spec.frames + 1
    for start, clip in enumerate(deployed):
        window = trained[start : start + spec.frames]
        # CPU and Jetson get float NCHW; RK gets uint8 NHWC and normalizes inside the model.
        assert np.array_equal(clip_to_nchw_f32(clip, spec), clip_to_nchw_f32(window, spec))
        baked = (clip_to_nhwc_u8(clip, spec).astype(np.float32) - spec.mean * 8) / np.float32(spec.std * 8)
        np.testing.assert_allclose(baked.transpose(0, 3, 1, 2), clip_to_nchw_f32(window, spec), atol=1e-6)


def test_file_input_matches_training(spec, video):
    deployed = _deployed_clips(spec, sources.iter_file_samples(video, spec.interval_s))
    _assert_same_inputs(spec, sample_video(video, spec), deployed)


def test_live_input_matches_training(spec, video, monkeypatch):
    """The RTSP path (BGR frames from the shared reader) ends in the same tensors."""
    frames = [s.frame_rgb[:, :, ::-1] for s in sources.iter_file_samples(video, spec.interval_s)]

    class _Camera:
        def __init__(self, _url, **_kwargs):
            self.left = list(frames)

        def read(self):
            return self.left.pop(0) if self.left else None

        def close(self):
            pass

    monkeypatch.setattr("retail_core.native.NativeVideoSource", _Camera)
    live = sources.iter_live_samples("rtsp://cam/1", interval_s=0.02, lost_after_s=5.0, max_pending=99)
    samples = [next(live)._replace(behind=False) for _ in frames]
    live.close()
    _assert_same_inputs(spec, sample_video(video, spec), _deployed_clips(spec, samples))


def test_training_dataset_returns_the_deployed_input(spec, video, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from tools.train_clip_classifier import CachedClipDataset, _cache_one

    item = _cache_one((video, 1, str(tmp_path), spec))
    blob, label = CachedClipDataset([item], spec)[0]
    last = _deployed_clips(spec, sources.iter_file_samples(video, spec.interval_s))[-1]
    assert int(label) == 1
    assert torch.equal(blob, torch.from_numpy(clip_to_nchw_f32(last, spec)[0]))
