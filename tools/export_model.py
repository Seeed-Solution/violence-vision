#!/usr/bin/env python3
"""Export static 640x640 ONNX (opset=17 + onnxsim) and optional RKNN FP16 model."""
from __future__ import annotations

import argparse
import os
import subprocess


def export_static_onnx(pt_path: str, imgsz: int = 640) -> str:
    from ultralytics import YOLO

    model = YOLO(pt_path)
    out_onnx = model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
    return str(out_onnx)


def convert_rknn(onnx_path: str, platform: str, out_rknn: str) -> None:
    from rknn.api import RKNN

    rknn = RKNN()
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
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
    args = ap.parse_args()

    onnx_path = args.weights
    if args.weights.endswith(".pt"):
        onnx_path = export_static_onnx(args.weights)

    if args.platform in {"rk3576", "rk3588"}:
        out_rknn = args.out or os.path.splitext(onnx_path)[0] + f".{args.platform}.rknn"
        convert_rknn(onnx_path, args.platform, out_rknn)
        print(f"Exported RKNN: {out_rknn}")
    else:
        print(f"Exported static ONNX: {onnx_path}")


if __name__ == "__main__":
    main()
