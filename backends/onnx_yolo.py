"""ONNX Runtime YOLO backend for local CPU/Spark validation."""
from __future__ import annotations

import numpy as np

from violence_core.types import DetectionBox

from .yolo_decode import decode_yolo_head, letterbox_rgb

DEFAULT_CLASSES = {0: "person", 1: "fight"}


class OnnxYoloDetector:
    """CPU/ORT YOLO detector implementing `detect(frame_rgb) -> list[DetectionBox]`."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        class_names: dict[int, str] | None = None,
        threads: int = 0,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0: all cores
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.class_names = class_names or DEFAULT_CLASSES

    def detect(self, frame_rgb: np.ndarray) -> list[DetectionBox]:
        h, w = frame_rgb.shape[:2]
        canvas, scale, pad = letterbox_rgb(frame_rgb, self.input_size)
        blob = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None]
        outputs = self.session.run(None, {self.input_name: blob})
        return decode_yolo_head(
            outputs[0],
            self.class_names,
            frame_width=w,
            frame_height=h,
            scale=scale,
            pad=pad,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )
