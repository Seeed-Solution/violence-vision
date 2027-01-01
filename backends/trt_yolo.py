"""TensorRT backend for NVIDIA Jetson Orin NX (no torch/ultralytics dependency)."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np

from violence_core.types import DetectionBox

from .cuda_rt import CUDA_DEVICE_TO_HOST, CUDA_HOST_TO_DEVICE, CudaRuntime
from .yolo_decode import decode_yolo_head, letterbox_rgb

DEFAULT_CLASSES = {0: "person", 1: "fight"}


def ensure_engine(model_path: str, fp16: bool = True, workspace_mb: int = 512) -> str:
    """Build a TensorRT FP16 engine from sibling `.onnx` if `.engine` is missing or older."""
    p = Path(model_path)
    onnx_path = p.with_suffix(".onnx")
    if p.exists() and not (onnx_path.exists() and onnx_path.stat().st_mtime > p.stat().st_mtime):
        return str(p)
    if not onnx_path.exists():
        raise FileNotFoundError(f"Missing TensorRT engine {p} and fallback ONNX {onnx_path}")
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parse failed for {onnx_path}: {errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    if hasattr(config, "builder_optimization_level"):
        config.builder_optimization_level = 2
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    print(f"[tensorrt] building FP16 engine {p} from {onnx_path} (first boot)...", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build_serialized_network failed for {onnx_path}")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".engine.tmp")
    with open(tmp, "wb") as f:
        f.write(bytes(serialized))
    os.replace(tmp, p)
    print(f"[tensorrt] saved engine {p}", flush=True)
    return str(p)


def read_plan(path: str) -> tuple[bytes, dict]:
    """Strip optional 4-byte length + JSON header from ultralytics `.engine` exports."""
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) > 5 and raw[4:5] == b"{":
        length = int.from_bytes(raw[:4], "little")
        if 0 < length <= len(raw) - 4:
            try:
                return raw[4 + length :], json.loads(raw[4 : 4 + length].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
    return raw, {}


class TrtYoloDetector:
    """Direct TensorRT YOLO detector implementing `detect(frame_rgb) -> list[DetectionBox]`."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        class_names: dict[int, str] | None = None,
    ) -> None:
        import tensorrt as trt

        self.trt = trt
        self.cu = CudaRuntime()
        self.stream = self.cu.create_stream()

        plan, _ = read_plan(ensure_engine(model_path))
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {model_path}")
        self.context = self.engine.create_execution_context()

        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)
        in_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        out_shape = tuple(self.engine.get_tensor_shape(self.output_name))

        self.in_bytes = int(np.prod(in_shape)) * 4
        self.out_shape = out_shape
        self.out_bytes = int(np.prod(out_shape)) * 4

        self.h_in_ptr = self.cu.host_alloc(self.in_bytes)
        self.h_out_ptr = self.cu.host_alloc(self.out_bytes)
        self.d_in_ptr = self.cu.malloc(self.in_bytes)
        self.d_out_ptr = self.cu.malloc(self.out_bytes)

        self.h_in = np.ctypeslib.as_array(
            ctypes.cast(self.h_in_ptr, ctypes.POINTER(ctypes.c_float)), shape=in_shape
        )
        self.h_out = np.ctypeslib.as_array(
            ctypes.cast(self.h_out_ptr, ctypes.POINTER(ctypes.c_float)), shape=out_shape
        )

        self.context.set_tensor_address(self.input_name, self.d_in_ptr.value)
        self.context.set_tensor_address(self.output_name, self.d_out_ptr.value)

        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.class_names = class_names or DEFAULT_CLASSES

    def detect(self, frame_rgb: np.ndarray) -> list[DetectionBox]:
        h, w = frame_rgb.shape[:2]
        canvas, scale, pad = letterbox_rgb(frame_rgb, self.input_size)
        blob = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None]
        np.copyto(self.h_in, blob)

        self.cu.memcpy_async(
            self.d_in_ptr, self.h_in_ptr, self.in_bytes, CUDA_HOST_TO_DEVICE, self.stream
        )
        self.context.execute_async_v3(stream_handle=self.stream.value)
        self.cu.memcpy_async(
            self.h_out_ptr, self.d_out_ptr, self.out_bytes, CUDA_DEVICE_TO_HOST, self.stream
        )
        self.cu.synchronize(self.stream)

        return decode_yolo_head(
            self.h_out,
            self.class_names,
            frame_width=w,
            frame_height=h,
            scale=scale,
            pad=pad,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )

    def close(self) -> None:
        self.cu.free(self.d_in_ptr)
        self.cu.free(self.d_out_ptr)
        self.cu.free_host(self.h_in_ptr)
        self.cu.free_host(self.h_out_ptr)
        self.cu.destroy_stream(self.stream)
