"""Unit tests for violence-vision contracts, proximity gate, debouncer, and decoder parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backends.clip_preprocess import softmax_fight_prob, stack_clip_frames
from backends.trt_yolo import read_plan
from backends.yolo_decode import decode_yolo_head
from contracts.validate_payload import check as check_contract
from violence_core import (
    BatchPublisher,
    DetectionBox,
    ViolenceAnalyzer,
    build_payload,
    has_close_interaction,
)


def test_close_interaction_gate():
    p1 = DetectionBox(0, "person", 0.9, 100, 100, 180, 300)
    p_far = DetectionBox(0, "person", 0.9, 900, 100, 980, 300)
    p_near = DetectionBox(0, "person", 0.9, 170, 110, 250, 310)
    assert has_close_interaction([p1, p_far], frame_width=1280, max_dist_pct=18.0) is False
    assert has_close_interaction([p1, p_near], frame_width=1280, max_dist_pct=18.0) is True


def test_analyzer_suppresses_single_person_false_positive():
    anz = ViolenceAnalyzer(window_size=5, min_hits=3, require_close_interaction=True, cooldown_s=2.0)
    p_alone = DetectionBox(0, "person", 0.9, 100, 100, 180, 300)
    fight = DetectionBox(1, "fight", 0.85, 95, 95, 190, 310)

    # Single person alone + fight box -> gated out when require_close_interaction=True
    for i in range(4):
        st = anz.update([p_alone, fight], frame_width=1280, timestamp_s=i * 0.2)
        assert st.active is False

    # Two close persons + fight box -> activates on 3rd hit
    p_near = DetectionBox(0, "person", 0.88, 160, 105, 240, 305)
    assert anz.update([p_alone, p_near, fight], frame_width=1280, timestamp_s=1.0).active is False
    assert anz.update([p_alone, p_near, fight], frame_width=1280, timestamp_s=1.2).active is False
    st = anz.update([p_alone, p_near, fight], frame_width=1280, timestamp_s=1.4)
    assert st.active is True
    assert st.close_interaction is True


def test_payload_contract_and_fixtures():
    fixture = Path(__file__).parent / "fixtures" / "valid_alerts.jsonl"
    for line in fixture.read_text(encoding="utf-8").splitlines():
        if line.strip():
            assert check_contract(json.loads(line)) == []

    anz = ViolenceAnalyzer(window_size=3, min_hits=1, require_close_interaction=False)
    dets = [
        DetectionBox(0, "person", 0.9, 100, 100, 200, 300),
        DetectionBox(1, "fight", 0.8, 90, 90, 220, 310),
    ]
    st = anz.update(dets, frame_width=1280, timestamp_s=1.0)
    payload = build_payload("rk3588-violence", "bus-cam-01", 1280, 720, dets, st, timestamp_ms=1000)
    assert check_contract(payload) == []

    pub = BatchPublisher(publish_hz=1.0)
    assert pub.maybe_publish(payload, 1.0) is True
    assert pub.maybe_publish(payload, 1.4) is False


def test_yolo_head_decode_and_read_plan(tmp_path):
    head = np.zeros((1, 6, 3), dtype=np.float32)
    head[0, :4, 0] = [320.0, 320.0, 100.0, 200.0]
    head[0, 4, 0] = 0.90  # person
    head[0, :4, 1] = [340.0, 320.0, 150.0, 210.0]
    head[0, 5, 1] = 0.82  # fight

    classes = {0: "person", 1: "fight"}
    res_a = decode_yolo_head(head, classes, 640, 640, scale=1.0, pad=(0.0, 0.0))
    res_b = decode_yolo_head(head.transpose(0, 2, 1), classes, 640, 640, scale=1.0, pad=(0.0, 0.0))
    assert res_a == res_b
    assert [d.label for d in res_a] == ["person", "fight"]

    meta = json.dumps({"imgsz": [640, 640]}).encode("utf-8")
    raw_plan = b"PLAN"
    eng = tmp_path / "v.engine"
    eng.write_bytes(len(meta).to_bytes(4, "little") + meta + raw_plan)
    plan, parsed = read_plan(str(eng))
    assert plan == raw_plan
    assert parsed["imgsz"] == [640, 640]


def test_clip_preprocess_and_clip_prob_gating():
    frames = [np.full((120, 160, 3), 128, dtype=np.uint8) for _ in range(8)]
    blob = stack_clip_frames(frames, size=224, crop_xyxy=(20, 20, 100, 100))
    assert blob.shape == (1, 24, 224, 224)
    assert blob.dtype == np.float32
    assert 0.49 <= float(blob.mean()) <= 0.51

    assert softmax_fight_prob(np.array([[0.0, 2.0]], dtype=np.float32)) > 0.85
    assert softmax_fight_prob(np.array([[2.0, 0.0]], dtype=np.float32)) < 0.15

    anz = ViolenceAnalyzer(window_size=3, min_hits=2, min_fight_confidence=0.6, require_close_interaction=True)
    p1 = DetectionBox(0, "person", 0.9, 100, 100, 180, 300)
    p2 = DetectionBox(0, "person", 0.9, 150, 100, 230, 300)
    # High clip probability but only 1 person -> suppressed
    assert anz.update([p1], 1280, 0.0, clip_fight_prob=0.95).active is False
    # 2 close persons + high clip probability -> activates on 2nd hit
    assert anz.update([p1, p2], 1280, 0.2, clip_fight_prob=0.95).active is False
    st = anz.update([p1, p2], 1280, 0.4, clip_fight_prob=0.95)
    assert st.active is True
    assert st.max_confidence == 0.95
