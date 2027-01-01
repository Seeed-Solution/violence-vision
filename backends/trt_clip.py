"""TensorRT backend for the temporal violence classifier (Jetson Orin NX)."""
from __future__ import annotations

import ctypes

import numpy as np

from violence_core.model_spec import ClipModelSpec

from .clip_preprocess import clip_to_nchw_f32, softmax_fight_prob
from .cuda_rt import CUDA_DEVICE_TO_HOST, CUDA_HOST_TO_DEVICE, CudaRuntime
from .trt_yolo import ensure_engine, read_plan


class TrtClipClassifier:
    """Predict fight probability from a `(T, S, S, 3)` uint8 clip of prepared frames."""

    def __init__(self, model_path: str, spec: ClipModelSpec) -> None:
        import tensorrt as trt

        self.spec = spec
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

    def predict_prob(self, clip: np.ndarray) -> float:
        np.copyto(self.h_in, clip_to_nchw_f32(clip, self.spec))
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
