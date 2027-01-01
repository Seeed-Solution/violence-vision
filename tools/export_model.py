#!/usr/bin/env python3
"""Export static 640x640 ONNX (opset=17 + onnxsim) and optional RKNN FP16 model."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from violence_core.model_spec import load_spec


def export_static_onnx(pt_path: str, imgsz: int = 640) -> str:
    from ultralytics import YOLO

    model = YOLO(pt_path)
    out_onnx = model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
    return str(out_onnx)


def convert_rknn(onnx_path: str, platform: str, out_rknn: str, mean: list[float], std: list[float]) -> None:
    from rknn.api import RKNN

    rknn = RKNN()
    rknn.config(
        mean_values=[mean],
        std_values=[std],
        target_platform=platform,
        optimization_level=3,
    )
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        raise RuntimeError(f"load_onnx failed: {ret}")
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError(f"rknn.build failed: {ret}")
    ret = rknn.export_rknn(out_rknn)
    if ret != 0:
        raise RuntimeError(f"export_rknn failed: {ret}")
    rknn.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="PyTorch .pt weights or .onnx path")
    ap.add_argument("--platform", choices=["onnx", "rk3576", "rk3588"], default="onnx")
    ap.add_argument("--out", default=None, help="Output .rknn path")
    ap.add_argument("--clip-spec", default=None, help="Settings file of the clip model (omit for the detector)")
    args = ap.parse_args()

    onnx_path = args.weights
    if args.weights.endswith(".pt"):
        onnx_path = export_static_onnx(args.weights)

    if args.platform in {"rk3576", "rk3588"}:
        out_rknn = args.out or os.path.splitext(onnx_path)[0] + f".{args.platform}.rknn"
        mean, std = [0.0] * 3, [255.0] * 3
        if args.clip_spec:
            spec = load_spec(args.clip_spec)
            mean, std = [*spec.mean] * spec.frames, [*spec.std] * spec.frames
        convert_rknn(onnx_path, args.platform, out_rknn, mean, std)
        print(f"Exported RKNN: {out_rknn}")
    else:
        print(f"Exported static ONNX: {onnx_path}")


if __name__ == "__main__":
    main()
