#!/usr/bin/env python3
"""Score a clip model with the deployed pipeline: missed fights, false alarms, time to alarm.

    uv run --extra onnx python tools/eval/fetch.py <videos>
    uv run --extra onnx python tools/eval/evaluate.py --clip-model m.onnx --detector yolo.onnx \
        --videos <videos> --rwf <dir containing RWF-2000/> --cache <dir> --out result.json

Sampling, input and alarm settings are read from the model's own `.json`. Person detections do not
depend on the clip model and are kept in `--cache`, so a second model is scored in about a minute.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2

from backends.onnx_clip import OnnxClipClassifier
from backends.onnx_yolo import OnnxYoloDetector
from backends.pipeline import ViolencePipeline
from backends.sources import iter_file_samples
from violence_core import DetectionBox, ViolenceAnalyzer
from violence_core.model_spec import load_spec_for

HERE = Path(__file__).resolve().parent
SCENE = {"max_dist_pct": 35.0, "min_person_confidence": 0.35, "cooldown_s": 5.0}  # as in boards/*/config.yaml
SWEEP = [(w, h, t) for w, h in ((5, 3), (10, 6), (10, 8)) for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]


class CachedDetector:
    """Detections of one video, stored by frame content and computed at most once."""

    def __init__(self, cache_file: Path, model_path: str) -> None:
        self.cache_file = cache_file
        self.model_path = model_path
        self.known = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        self.model = None

    def detect(self, frame_rgb):
        key = hashlib.md5(frame_rgb.tobytes()).hexdigest()
        if key not in self.known:
            self.model = self.model or OnnxYoloDetector(self.model_path, threads=2)
            self.known[key] = [[d.class_id, d.label, d.confidence, d.x1, d.y1, d.x2, d.y2]
                               for d in self.model.detect(frame_rgb)]
        return [DetectionBox(*d) for d in self.known[key]]

    def save(self) -> None:
        if self.model is not None:
            self.cache_file.write_text(json.dumps(self.known))


def run_video(job: dict) -> dict:
    """Per-sample times, probabilities and alarm states of one video."""
    cv2.setNumThreads(1)
    clf = OnnxClipClassifier(job["clip_model"], load_spec_for(job["clip_model"]), threads=1)
    stat = Path(job["detector"]).stat()
    key = hashlib.md5(f"{job['path']}|{stat.st_size}".encode()).hexdigest()
    detector = CachedDetector(Path(job["cache"]) / f"{key}.json", job["detector"])
    with contextlib.redirect_stdout(io.StringIO()):  # not once per video
        pipe = ViolencePipeline({"device_id": "eval", "stream_id": "eval", "analyzer": SCENE}, detector, clf)
    times, probs, active, blank = [], [], [], 0
    for frame, ts_s, _behind in iter_file_samples(job["path"], clf.spec.interval_s):
        if ts_s >= job["max_s"]:
            break
        payload, _dets, prob = pipe.process(frame, ts_s)
        times.append(round(ts_s, 3))
        probs.append(None if prob is None else round(prob, 4))
        active.append(payload["alarm"]["active"])
        blank += payload["video_status"] != "ok"
    detector.save()
    return {**{k: job[k] for k in ("id", "kind", "seen_in_training")}, "interval_s": clf.spec.interval_s,
            "times": times, "probs": probs, "active": active, "blank_samples": blank}


def replay(video: dict, window: int, hits: int, threshold: float) -> list[bool]:
    """Alarm states of the stored probabilities under other decision settings."""
    anz = ViolenceAnalyzer(window, hits, threshold, cooldown_s=SCENE["cooldown_s"])
    return [anz.update([], 1, t, clip_fight_prob=p or 0.0).active for t, p in zip(video["times"], video["probs"])]


def summarize(videos: list[dict], states: list[list[bool]]) -> dict:
    def share(kind: str, unseen_only: bool = False) -> tuple[int, int]:
        picked = [any(s) for v, s in zip(videos, states)
                  if v["kind"] == kind and not (unseen_only and v["seen_in_training"])]
        return sum(picked), len(picked)

    first = [v["times"][s.index(True)] for v, s in zip(videos, states) if v["kind"] == "fight" and any(s)]
    daily = [(v, s) for v, s in zip(videos, states) if v["kind"] == "everyday"]
    return {
        "fight_clips_alarmed": share("fight"),
        "fight_clips_alarmed_unseen_sources": share("fight", unseen_only=True),
        "normal_clips_alarmed": share("normal"),
        "median_s_to_alarm": round(statistics.median(first), 1) if first else None,
        "everyday_videos_alarmed": share("everyday"),
        "everyday_alarms": sum(b and not a for _v, s in daily for a, b in zip([False, *s], s)),
        "everyday_alarm_s": round(sum(sum(s) * v["interval_s"] for v, s in daily), 1),
        "everyday_total_s": round(sum(len(s) * v["interval_s"] for v, s in daily), 1),
    }


def row(label: str, r: dict) -> str:
    def pct(x):
        return f"{100 * x[0] / x[1]:3.0f}% ({x[0]}/{x[1]})" if x[1] else "-"

    return (f"{label:18} fights {pct(r['fight_clips_alarmed']):14} unseen {pct(r['fight_clips_alarmed_unseen_sources']):12}"
            f" normal clips {pct(r['normal_clips_alarmed']):12} to alarm {r['median_s_to_alarm']} s"
            f"  everyday {r['everyday_alarms']} alarms, {r['everyday_alarm_s']}/{r['everyday_total_s']} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip-model", required=True)
    ap.add_argument("--detector", required=True, help="Stage-1 ONNX model")
    ap.add_argument("--videos", type=Path, required=True, help="Directory filled by fetch.py")
    ap.add_argument("--rwf", type=Path, help="Directory that contains RWF-2000/")
    ap.add_argument("--everyday", type=Path, nargs="*", default=[], help="More videos without violence")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    listed = json.loads((HERE / "videos.json").read_text(encoding="utf-8"))["videos"]
    jobs = [{"id": v["id"], "kind": "everyday", "path": args.videos / v["file"], "max_s": v["max_s"]} for v in listed]
    jobs += [{"id": p.stem, "kind": "everyday", "path": p, "max_s": 50} for p in args.everyday]
    if args.rwf:
        with open(HERE / "rwf_clips.csv", encoding="utf-8", newline="") as f:
            jobs += [{"id": r["path"], "kind": "fight" if r["fight"] == "1" else "normal", "path": args.rwf / r["path"],
                      "max_s": 50, "seen_in_training": r["source_in_mbv3_training"] == "1"} for r in csv.DictReader(f)]
    missing = [str(j["path"]) for j in jobs if not j["path"].is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} videos are missing, first: {missing[0]}")
    shared = {"clip_model": args.clip_model, "detector": args.detector, "cache": str(args.cache), "seen_in_training": False}
    jobs = [{**shared, **j, "path": str(j["path"])} for j in jobs]

    with ProcessPoolExecutor(args.workers) as pool:
        videos = list(pool.map(run_video, jobs))
    gate = load_spec_for(args.clip_model).require_close_interaction
    print(f"close-interaction gate: {'off' if gate is False else 'on'}")
    result = summarize(videos, [v["active"] for v in videos])
    print(row("model settings", result))
    for v in videos:
        if v["kind"] == "everyday":
            print(f"  {v['id']:24} {sum(v['active']) * v['interval_s']:5.1f} s in alarm,"
                  f" highest {max((p for p in v['probs'] if p is not None), default=0):.2f}")
    print(f"  samples judged as no picture: {sum(v['blank_samples'] for v in videos)}")
    print("other settings (hits/window, threshold):")
    sweep = {}
    for window, hits, threshold in SWEEP:
        name = f"{hits}/{window} {threshold:.2f}"
        sweep[name] = summarize(videos, [replay(v, window, hits, threshold) for v in videos])
        print(row("  " + name, sweep[name]))
    args.out.write_text(json.dumps({"model_settings": result, "sweep": sweep, "videos": videos}), encoding="utf-8")


if __name__ == "__main__":
    main()
