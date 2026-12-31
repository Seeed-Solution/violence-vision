"""Minimal ctypes wrapper around host `libcudart.so` (avoids pycuda/torch)."""
from __future__ import annotations

import ctypes

CUDA_HOST_TO_DEVICE = 1
CUDA_DEVICE_TO_HOST = 2
CUDA_STREAM_NON_BLOCKING = 1


def _load_cudart() -> ctypes.CDLL:
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("libcudart.so not found; ensure NVIDIA runtime is mounted")


class CudaRuntime:
    """Thin CUDA runtime wrapper using non-blocking stream and pinned host memory."""

    def __init__(self) -> None:
        self.lib = _load_cudart()

    def _check(self, err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"{op} failed with CUDA error {err}")

    def create_stream(self) -> ctypes.c_void_p:
        stream = ctypes.c_void_p()
        err = self.lib.cudaStreamCreateWithFlags(ctypes.byref(stream), CUDA_STREAM_NON_BLOCKING)
        self._check(err, "cudaStreamCreateWithFlags")
        return stream

    def destroy_stream(self, stream: ctypes.c_void_p) -> None:
        if stream:
            self.lib.cudaStreamDestroy(stream)

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cudaMalloc")
        return ptr

    def free(self, ptr: ctypes.c_void_p) -> None:
        if ptr:
            self.lib.cudaFree(ptr)

    def host_alloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(
            self.lib.cudaHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes), 0),
            "cudaHostAlloc",
        )
        return ptr

    def free_host(self, ptr: ctypes.c_void_p) -> None:
        if ptr:
            self.lib.cudaFreeHost(ptr)

    def memcpy_async(
        self, dst: ctypes.c_void_p, src: ctypes.c_void_p, nbytes: int, kind: int, stream: ctypes.c_void_p
    ) -> None:
        err = self.lib.cudaMemcpyAsync(dst, src, ctypes.c_size_t(nbytes), kind, stream)
        self._check(err, "cudaMemcpyAsync")

    def synchronize(self, stream: ctypes.c_void_p) -> None:
        self._check(self.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")
