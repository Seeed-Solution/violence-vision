#!/usr/bin/env python3
"""Train 8-frame stacked 2D MobileNetV3-Small classifier on Bus Violence + RWF-2000 video labels.

Pre-extracts and caches 8-frame `(8, 224, 224, 3)` uint8 tensors once using parallel workers,
so every training epoch runs purely from cached tensors without repeated video decoding.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models


def _sample_8_frames_uint8(video_path: Path, size: int = 224) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sampled: list[np.ndarray] = []
    if total >= 8:
        indices = np.linspace(0, total - 1, 8, dtype=int)
        for target in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(target))
            ok, bgr = cap.read()
            if ok:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sampled.append(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR))
            elif sampled:
                sampled.append(sampled[-1].copy())
    else:
        frames_all = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames_all.append(bgr)
        if frames_all:
            for i in np.linspace(0, len(frames_all) - 1, 8, dtype=int):
                rgb = cv2.cvtColor(frames_all[i], cv2.COLOR_BGR2RGB)
                sampled.append(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR))
    cap.release()
    if not sampled:
        return None
    while len(sampled) < 8:
        sampled.append(sampled[-1].copy())
    return np.stack(sampled[:8], axis=0).astype(np.uint8)  # (8, H, W, 3)


def _cache_one(args: tuple[str, int, str, int]) -> tuple[str, int] | None:
    video_str, label, cache_dir_str, size = args
    vp = Path(video_str)
    key = hashlib.md5(video_str.encode("utf-8")).hexdigest()
    out_npy = Path(cache_dir_str) / f"{key}.npy"
    if not out_npy.exists():
        arr = _sample_8_frames_uint8(vp, size=size)
        if arr is None:
            return None
        np.save(out_npy, arr)
    return str(out_npy), label


class CachedClipDataset(Dataset):
    def __init__(self, items: list[tuple[str, int]], train: bool = False) -> None:
        self.items = items
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        npy_path, label = self.items[idx]
        arr = np.load(npy_path)  # (8, H, W, 3) uint8
        if self.train and random.random() < 0.5:
            arr = arr[:, :, ::-1, :]
        # (8, H, W, 3) -> (24, H, W) float32 [0, 1]
        blob = np.transpose(arr.astype(np.float32) / 255.0, (0, 3, 1, 2)).reshape(-1, arr.shape[1], arr.shape[2])
        return torch.from_numpy(np.ascontiguousarray(blob)), torch.tensor(label, dtype=torch.long)


def build_model(num_classes: int = 2) -> nn.Module:
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    old_conv = m.features[0][0]
    new_conv = nn.Conv2d(
        24,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    with torch.no_grad():
        new_conv.weight.copy_(old_conv.weight.repeat(1, 8, 1, 1) / 8.0)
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
    ap.add_argument("--cache-dir", default="data/clip_cache")
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    clips = collect_clips(Path(args.raw_dir))
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Pre-extracting 8 frames for {len(clips)} clips...", flush=True)

    train_items: list[tuple[str, int]] = []
    val_items: list[tuple[str, int]] = []
    tasks = [(str(p), lbl, str(cache_dir), 224) for p, lbl in clips]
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
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    train_dl = DataLoader(CachedClipDataset(train_items, train=True), batch_size=args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(CachedClipDataset(val_items, train=False), batch_size=args.batch, shuffle=False, num_workers=2)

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
    dummy = torch.randn(1, 24, 224, 224)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )
    print(f"CLIP_DONE best_acc={best_acc:.4f} onnx={onnx_path}", flush=True)


if __name__ == "__main__":
    main()
