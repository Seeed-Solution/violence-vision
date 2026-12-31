#!/usr/bin/env python3
"""Train YOLOv8n/YOLO11n (person + fight) and export static 640x640 ONNX (+ onnxsim)."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data.yaml", help="YOLO data.yaml path")
    ap.add_argument("--base", default="yolo11n.pt", help="Base checkpoint (yolo11n.pt / yolov8n.pt)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="violence")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.base)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
    )

    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    onnx_path = Path(
        best_model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, dynamic=False)
    )
    print(f"Training + static ONNX export complete: {onnx_path}")


if __name__ == "__main__":
    main()
