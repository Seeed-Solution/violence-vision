"""Live sampling, loss of picture, and alarm timing."""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import pytest

from backends.pipeline import ViolencePipeline, is_blank, make_analyzer
from backends.sources import IntervalSampler, iter_live_samples
from contracts.validate_payload import check
from sensecraft_showcase.server import ShowcaseEngine
import ui.server as ui_server
from violence_core import DetectionBox, ViolenceAnalyzer

CFG = {"device_id": "d", "stream_id": "s", "analyzer": {"max_dist_pct": 35.0, "cooldown_s": 5.0}}
PAIR = [DetectionBox(0, "person", 0.9, 100, 100, 180, 300), DetectionBox(0, "person", 0.9, 150, 100, 230, 300)]


class _Detector:
    def __init__(self):
        self.dets = PAIR

    def detect(self, _frame):
        return self.dets


class _Fight:
    def __init__(self, spec, prob=0.99):
        self.spec, self.prob, self.calls = spec, prob, 0

    def predict_prob(self, _clip):
        self.calls += 1
        return self.prob


def _pipeline(spec):
    return ViolencePipeline(CFG, _Detector(), _Fight(spec))


def _run(pipe, scene, start_s, count):
    return [pipe.process(scene(i), start_s + i * 0.2)[0] for i in range(count)]


# --- sampling --------------------------------------------------------------

@pytest.mark.parametrize("fps", [15, 24, 25, 29.97, 30, 60])
def test_sampler_keeps_five_per_second(fps):
    sampler = IntervalSampler(0.2)
    taken = [i / fps for i in range(round(10 * fps)) if sampler.take(i / fps)]
    assert len(taken) == pytest.approx(50, abs=1)
    assert np.diff(taken).min() > 0.2 - 1 / fps - 1e-6 and np.diff(taken).max() < 0.2 + 1 / fps + 1e-6


class _Camera:
    """25 fps stream seen through the shared reader: read() returns the newest frame."""

    lost = (1e9, 1e9)

    def __init__(self, _url, **_kwargs):
        self.t0, self.closed = time.monotonic(), False
        _Camera.last = self

    def read(self):
        t = time.monotonic() - self.t0
        if self.lost[0] <= t < self.lost[1]:
            time.sleep(0.05)
            return None
        time.sleep(0.04 - t % 0.04)
        frame = np.zeros((4, 4, 3), np.uint8)
        frame[0, 0] = [0, 0, min(255, int((time.monotonic() - self.t0) * 25))]
        return frame

    def close(self):
        self.closed = True


def test_slow_inference_neither_falls_behind_nor_changes_the_interval(monkeypatch):
    monkeypatch.setattr("retail_core.native.NativeVideoSource", _Camera)
    monkeypatch.setattr(_Camera, "lost", (1e9, 1e9))
    times, shown, ages = [], [], []
    for frame, ts_s, behind in iter_live_samples("rtsp://cam/1", 0.2):
        times.append(ts_s)
        shown.append(int(frame[0, 0, 0]))
        if not behind:
            ages.append(time.monotonic() - ts_s)
            time.sleep(0.35)
        if ts_s - times[0] > 4:
            break
    assert np.median(np.diff(times)) == pytest.approx(0.2, abs=0.05)
    assert shown[-1] - shown[0] == pytest.approx((times[-1] - times[0]) * 25, abs=6)  # content is real time
    assert ages[-1] < 0.6
    assert _Camera.last.closed


def test_lost_stream_is_reported_and_recovers(monkeypatch):
    monkeypatch.setattr("retail_core.native.NativeVideoSource", _Camera)
    monkeypatch.setattr(_Camera, "lost", (0.5, 2.0))
    seen = []
    for frame, _ts, _behind in iter_live_samples("rtsp://cam/1", 0.1, lost_after_s=0.5):
        if not seen or seen[-1] != (frame is not None):
            seen.append(frame is not None)
        if len(seen) == 3:
            break
    assert seen == [True, False, True]


# --- no picture ------------------------------------------------------------

def test_blank_detection(scene):
    noise = np.random.default_rng(0).integers(0, 8, (360, 640, 3), np.uint8)
    assert is_blank(noise)
    assert is_blank(np.full((360, 640, 3), 128, np.uint8))
    dated = noise.copy()
    dated[8:24, 8:200] = 255  # date overlay on a black picture
    assert is_blank(dated)
    assert not is_blank(scene(0))
    assert not is_blank(scene(0) // 10)  # a night scene: dark but visible


@pytest.mark.parametrize("bad,status", [(None, "lost"), (np.zeros((360, 640, 3), np.uint8), "blank")])
def test_no_picture_ends_the_alarm_and_needs_a_full_new_clip(spec, scene, bad, status):
    pipe = _pipeline(spec)
    alarms = [p["alarm"]["active"] for p in _run(pipe, scene, 0.0, 13)]
    assert alarms == [False] * 12 + [True]  # 8 frames for the clip, then the 6th hit

    payload, dets, prob = pipe.process(bad, 2.6)
    assert payload["video_status"] == status and payload["alarm"]["active"] is False
    assert dets == [] and prob is None and payload["detections"] == []
    assert check(payload) == []

    calls = pipe.clip_clf.calls
    after = _run(pipe, scene, 2.8, 7)
    assert pipe.clip_clf.calls == calls
    assert all(p["video_status"] == "ok" and not p["alarm"]["active"] for p in after)


def test_engine_shows_no_video_instead_of_normal(spec, scene):
    published = []
    publisher = type("P", (), {"maybe_publish": lambda _s, payload, _t: published.append(payload)})()
    step = ui_server._build_step_fn(_pipeline(spec), publisher)
    states = []

    def frames(_src):
        yield scene(0), time.monotonic(), False
        states.append((engine.latest_state["video_status"], bool(engine.latest_jpeg)))
        yield None, time.monotonic(), False
        states.append((engine.latest_state["video_status"], bool(engine.latest_jpeg)))
        engine.stop()

    engine = ShowcaseEngine({}, {"rtsp": "rtsp://cam/1"}, frames, step, "TEST")
    assert engine.latest_state["video_status"] == "connecting"
    engine.run_loop()
    assert states == [("ok", True), ("lost", False)]
    assert [p["video_status"] for p in published] == ["ok", "lost"]


def test_source_error_clears_the_last_result(spec, scene):
    def frames(_src):
        yield scene(0), time.monotonic(), False
        raise RuntimeError("decoder died")

    engine = ShowcaseEngine({}, {"rtsp": "rtsp://cam/1"}, frames, ui_server._build_step_fn(_pipeline(spec)), "TEST")
    engine._interruptible_sleep = lambda _s: engine.stop()
    engine.run_loop()
    assert engine.latest_state["video_status"] == "lost" and engine.latest_state["payload"] == {}
    assert engine.latest_jpeg == b"" and engine.latest_state["source_error"] == "decoder died"


# --- decision --------------------------------------------------------------

def test_people_close_anywhere_in_the_clip_open_the_gate(spec, scene):
    pipe = _pipeline(spec)
    _run(pipe, scene, 0.0, 8)
    assert pipe.clip_clf.calls == 1
    pipe.detector.dets = PAIR[:1]  # merged into one box
    for i in range(8, 20):
        pipe.process(scene(i), i * 0.2)
    assert pipe.clip_clf.calls == 1 + 7  # last close frame is still inside 7 more clips


@pytest.mark.parametrize(
    "model,board,runs,source",
    [
        (None, None, False, "true (from default)"),
        (None, True, False, "true (from board config)"),
        (None, False, True, "false (from board config)"),
        (False, True, True, "false (from clip model file)"),
        (True, False, False, "true (from clip model file)"),
    ],
)
def test_interaction_gate_on_and_off(spec, scene, capsys, model, board, runs, source):
    """One person in view: without the gate the clip model still decides and can raise the alarm."""
    cfg = {**CFG, "analyzer": {} if board is None else {"require_close_interaction": board}}
    detector = _Detector()
    detector.dets = PAIR[:1]
    pipe = ViolencePipeline(cfg, detector, _Fight(dataclasses.replace(spec, require_close_interaction=model)))
    assert f"require_close_interaction={source}" in capsys.readouterr().out
    last = _run(pipe, scene, 0.0, 13)[-1]
    assert pipe.clip_clf.calls == (6 if runs else 0)
    assert last["alarm"]["active"] is runs
    assert last["alarm"]["close_interaction"] is False  # still reported as seen


def test_gate_off_runs_without_anyone_detected(spec, scene):
    pipe = ViolencePipeline(CFG, _Detector(), _Fight(dataclasses.replace(spec, require_close_interaction=False)))
    pipe.detector.dets = []
    assert _run(pipe, scene, 0.0, 13)[-1]["alarm"]["active"] is True
    assert pipe.process(None, 2.6)[0]["alarm"]["active"] is False  # no picture still wins


def test_frames_skipped_by_inference_still_fill_the_clip(spec, scene):
    pipe = _pipeline(spec)
    assert all(pipe.process(scene(i), i * 0.2, behind=i % 2 == 0) is None for i in range(0, 7, 2))
    pipe.reset()
    for i in range(8):
        pipe.process(scene(i), i * 0.2, behind=i % 2 == 0)
    assert pipe.clip_clf.calls == 1


def test_alarm_is_held_for_real_seconds():
    anz = ViolenceAnalyzer(window_size=2, min_hits=1, min_fight_confidence=0.5, cooldown_s=5.0)
    assert anz.update(PAIR, 640, 100.0, clip_fight_prob=0.9).active
    anz.update(PAIR, 640, 100.2, clip_fight_prob=0.0)
    assert anz.update(PAIR, 640, 105.1, clip_fight_prob=0.0).active
    assert not anz.update(PAIR, 640, 105.3, clip_fight_prob=0.0).active


def test_model_settings_win_over_board_config(spec, capsys):
    anz = make_analyzer({"analyzer": {"min_fight_confidence": 0.55, "min_hits": 1, "max_dist_pct": 20.0}}, spec)
    assert (anz.min_fight_confidence, anz.min_hits, anz.window_size) == (0.9, 6, 10)
    assert anz.max_dist_pct == 20.0
    assert "analyzer.min_fight_confidence, analyzer.min_hits ignored" in capsys.readouterr().out
