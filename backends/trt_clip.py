"""TensorRT backend for 8-frame temporal violence classifier (Jetson Orin NX)."""
from __future__ import annotations

from collections.abc import Sequence
import ctypes

import numpy as np

from .clip_preprocess import ClipFrameBuffer, softmax_fight_prob, stack_clip_frames
from .cuda_rt import CUDA_DEVICE_TO_HOST, CUDA_HOST_TO_DEVICE, CudaRuntime
from .trt_yolo import ensure_engine, read_plan


class TrtClipClassifier:
    """Predict fight probability on TensorRT from 8 RGB frames `(1, 24, 224, 224)`."""

    def __init__(self, model_path: str, input_size: int = 224) -> None:
        import tensorrt as trt

        self.cu = CudaRuntime()
        self.stream = self.cu.create_stream()

        plan, _ = read_plan(ensure_engine(model_path))
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {model_path}")
        self.context = self.engine.create_execution_context()

        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)
        in_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        out_shape = tuple(self.engine.get_tensor_shape(self.output_name))

        self.in_bytes = int(np.prod(in_shape)) * 4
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

    def predict_prob(
        self,
        frames_rgb: ClipFrameBuffer | Sequence[np.ndarray],
        crop_xyxy: tuple[float, float, float, float] | None = None,
    ) -> float:
        if isinstance(frames_rgb, ClipFrameBuffer):
            blob = frames_rgb.stack_nchw_f32(crop_xyxy=crop_xyxy, size=self.input_size)
        else:
            blob = stack_clip_frames(frames_rgb, size=self.input_size, crop_xyxy=crop_xyxy)
        np.copyto(self.h_in, blob)
        self.cu.memcpy_async(
            self.d_in_ptr, self.h_in_ptr, self.in_bytes, CUDA_HOST_TO_DEVICE, self.stream
        )
        self.context.execute_async_v3(stream_handle=self.stream.value)
        self.cu.memcpy_async(
            self.h_out_ptr, self.d_out_ptr, self.out_bytes, CUDA_DEVICE_TO_HOST, self.stream
        )
        self.cu.synchronize(self.stream)
        return softmax_fight_prob(self.h_out)

    def close(self) -> None:
        self.cu.free(self.d_in_ptr)
        self.cu.free(self.d_out_ptr)
        self.cu.free_host(self.h_in_ptr)
        self.cu.free_host(self.h_out_ptr)
        self.cu.destroy_stream(self.stream)
