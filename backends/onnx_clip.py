"""ONNX Runtime backend for 8-frame temporal violence classifier."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .clip_preprocess import ClipFrameBuffer, softmax_fight_prob, stack_clip_frames


class OnnxClipClassifier:
    """Predict fight probability from 8 RGB frames `(1, 24, 224, 224)`."""

    def __init__(self, model_path: str, input_size: int = 224) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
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
        out = self.session.run(None, {self.input_name: blob})[0]
        return softmax_fight_prob(out)
