#!/usr/bin/env python3
"""Train the stacked-frame MobileNetV3-Small classifier on Bus Violence + RWF-2000 video labels.

Frames are sampled and scaled by the same functions the deployed pipeline uses, as described by
the model settings file (`--spec`), and cached once as `(N, S, S, 3)` uint8 per video.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backends.clip_preprocess import clip_to_nchw_f32, sample_video
from violence_core.model_spec import ClipModelSpec, load_spec, spec_path_for


def _cache_one(args: tuple[str, int, str, ClipModelSpec]) -> tuple[str, int] | None:
    video_str, label, cache_dir_str, spec = args
    key = hashlib.md5(f"{video_str}|{spec}".encode("utf-8")).hexdigest()
    out_npy = Path(cache_dir_str) / f"{key}.npy"
    if not out_npy.exists():
        frames = sample_video(video_str, spec)
        if len(frames) < spec.frames:
            return None
        np.save(out_npy, frames)
    return str(out_npy), label


class CachedClipDataset(Dataset):
    """`spec.frames` consecutive samples per video: a random window in training, the last one otherwise."""

    def __init__(self, items: list[tuple[str, int]], spec: ClipModelSpec, train: bool = False) -> None:
        self.items = items
        self.spec = spec
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        npy_path, label = self.items[idx]
        frames = np.load(npy_path, mmap_mode="r")  # (N, S, S, 3) uint8, interval_s apart
        last = len(frames) - self.spec.frames
        start = random.randint(0, last) if self.train else last
        clip = np.array(frames[start : start + self.spec.frames])
        if self.train and random.random() < 0.5:
            clip = clip[:, :, ::-1, :]
        return torch.from_numpy(clip_to_nchw_f32(clip, self.spec)[0]), torch.tensor(label, dtype=torch.long)


def build_model(frames: int, num_classes: int = 2) -> nn.Module:
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    old_conv = m.features[0][0]
    new_conv = nn.Conv2d(
        frames * 3,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    with torch.no_grad():
        new_conv.weight.copy_(old_conv.weight.repeat(1, frames, 1, 1) / frames)
    m.features[0][0] = new_conv
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    return m


def collect_clips(raw_dir: Path) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    for ext in ("*.mp4", "*.avi"):
        for p in raw_dir.rglob(ext):
            lower = str(p).lower()
            if "noviolence" in lower or "nonfight" in lower or "non_fight" in lower:
                items.append((p, 0))
            elif "violence" in lower or "fight" in lower:
                items.append((p, 1))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--spec", default="model_specs/violence_clip_mbv3.json", help="Model settings file")
    ap.add_argument("--cache-dir", default="data/clip_cache")
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    spec = load_spec(args.spec)

    clips = collect_clips(Path(args.raw_dir))
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Sampling {len(clips)} clips every {spec.interval_s} s...", flush=True)

    train_items: list[tuple[str, int]] = []
    val_items: list[tuple[str, int]] = []
    tasks = [(str(p), lbl, str(cache_dir), spec) for p, lbl in clips]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_cache_one, t): t[0] for t in tasks}
        done = 0
        for fut in as_completed(futures):
            done += 1
            res = fut.result()
            if res is not None:
                vpath = futures[fut]
                h = int(hashlib.md5(vpath.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
                (val_items if h < args.val_ratio else train_items).append(res)
            if done % 500 == 0 or done == len(tasks):
                print(f"Cached {done}/{len(tasks)} clips", flush=True)

    print(f"Clips ready: train={len(train_items)} val={len(val_items)}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(spec.frames).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    train_dl = DataLoader(CachedClipDataset(train_items, spec, train=True), batch_size=args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(CachedClipDataset(val_items, spec), batch_size=args.batch, shuffle=False, num_workers=2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    best_pt = out_dir / "violence_clip_mbv3.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(dim=1)
                correct += int((pred == y).sum())
                total += len(y)
        acc = correct / max(1, total)
        print(f"Epoch {ep}/{args.epochs} val_acc={acc:.4f} ({correct}/{total})", flush=True)
        if acc >= best_acc:
            best_acc = acc
            torch.save(model.state_dict(), best_pt)

    model.load_state_dict(torch.load(best_pt, map_location="cpu"))
    model.eval().cpu()
    onnx_path = out_dir / "violence_clip_mbv3.onnx"
    dummy = torch.randn(1, spec.frames * 3, spec.size, spec.size)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )
    shutil.copyfile(args.spec, spec_path_for(onnx_path))
    print(f"CLIP_DONE best_acc={best_acc:.4f} onnx={onnx_path}", flush=True)


if __name__ == "__main__":
    main()
