#!/usr/bin/env python3
"""Download Bus Violence + RWF-2000, extract keyframes with video-level split, and auto-label person+fight."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import random
import shutil
import subprocess

import cv2
import numpy as np
import yaml


def _extract_clip_frames(video_path: Path, fps_sample: float = 2.0, max_frames: int = 8) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    step = max(1, int(round(fps / fps_sample)))
    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append(bgr)
        idx += 1
    cap.release()
    return frames


def _union_fight_box(person_boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float] | None:
    """Build a fight bounding box from the closest interacting pair of persons."""
    if len(person_boxes) < 2:
        return None
    best_pair = None
    best_dist = 1e9
    for i in range(len(person_boxes)):
        ax1, ay1, ax2, ay2 = person_boxes[i]
        acx, acy = (ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5
        for j in range(i + 1, len(person_boxes)):
            bx1, by1, bx2, by2 = person_boxes[j]
            bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
            dist = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_pair = (
                    min(ax1, bx1),
                    min(ay1, by1),
                    max(ax2, bx2),
                    max(ay2, by2),
                )
    return best_pair


def _to_yolo_line(cls_id: int, box: tuple[float, float, float, float], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    cx = max(0.0, min(1.0, ((x1 + x2) * 0.5) / w))
    cy = max(0.0, min(1.0, ((y1 + y2) * 0.5) / h))
    bw = max(0.0, min(1.0, (x2 - x1) / w))
    bh = max(0.0, min(1.0, (y2 - y1) / h))
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def download_datasets(raw_dir: Path, skip_bus: bool = False, skip_rwf: bool = False) -> list[tuple[Path, bool]]:
    """Download Bus Violence (Zenodo) and RWF-2000 (HF) and return `(video_path, is_violent)` list."""
    clips: list[tuple[Path, bool]] = []

    if not skip_bus:
        bus_dir = raw_dir / "bus_violence"
        bus_dir.mkdir(parents=True, exist_ok=True)
        zip_path = bus_dir / "bus-violence.zip"
        if not zip_path.exists():
            subprocess.run(
                ["curl", "-L", "-o", str(zip_path), "https://zenodo.org/api/records/7044203/files/bus-violence.zip/content"],
                check=False,
            )
        if zip_path.exists() and zip_path.stat().st_size > 10000:
            subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(bus_dir)], check=False)
        for vp in bus_dir.rglob("*.mp4"):
            lower = str(vp).lower()
            is_v = ("noviolence" not in lower and "non" not in lower) and ("viol" in lower or "fight" in lower)
            clips.append((vp, is_v))

    if not skip_rwf:
        rwf_dir = raw_dir / "rwf2000"
        if not (rwf_dir / "RWF-2000").exists():
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id="DanJoshua/RWF-2000", repo_type="dataset", local_dir=str(rwf_dir))
        for ext in ("*.avi", "*.mp4"):
            for vp in rwf_dir.rglob(ext):
                lower = str(vp).lower()
                is_v = "non" not in lower and "fight" in lower
                clips.append((vp, is_v))

    return clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="Output dataset root")
    ap.add_argument("--base-person-model", default="yolo11n.pt", help="Pretrained COCO model for person boxes")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--max-clips", type=int, default=0, help="Optional cap on clips for quick smoke runs")
    ap.add_argument("--skip-bus", action="store_true")
    ap.add_argument("--skip-rwf", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    clips = download_datasets(raw_dir, skip_bus=args.skip_bus, skip_rwf=args.skip_rwf)
    if args.max_clips > 0:
        random.Random(42).shuffle(clips)
        clips = clips[: args.max_clips]
    if not clips:
        raise RuntimeError("No video clips found after download")

    from ultralytics import YOLO

    person_detector = YOLO(args.base_person_model)

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    kept = 0
    for clip_path, is_violent in clips:
        # Video-level deterministic split to prevent frame leakage across train/val.
        h_val = int(hashlib.md5(str(clip_path).encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "val" if h_val < args.val_ratio else "train"

        frames = _extract_clip_frames(clip_path)
        for f_idx, bgr in enumerate(frames):
            fh, fw = bgr.shape[:2]
            res = person_detector.predict(bgr, classes=[0], conf=0.35, verbose=False)[0]
            p_boxes = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().numpy()] if res.boxes is not None else []
            if not p_boxes:
                continue

            lines = [_to_yolo_line(0, b, fw, fh) for b in p_boxes]
            if is_violent:
                f_box = _union_fight_box(p_boxes)
                if f_box is not None:
                    lines.append(_to_yolo_line(1, f_box, fw, fh))

            stem = f"{clip_path.stem}_{abs(hash(str(clip_path))) % 100000}_{f_idx:03d}"
            cv2.imwrite(str(out_dir / "images" / split / f"{stem}.jpg"), bgr)
            (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            kept += 1

    data_yaml = out_dir / "data.yaml"
    cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person", 1: "fight"},
    }
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Prepared {kept} labeled frames across {len(clips)} clips -> {data_yaml}")


if __name__ == "__main__":
    main()
