"""ONNX Runtime backend for the temporal violence classifier."""
from __future__ import annotations

import numpy as np

from violence_core.model_spec import ClipModelSpec

from .clip_preprocess import clip_to_nchw_f32, softmax_fight_prob


class OnnxClipClassifier:
    """Predict fight probability from a `(T, S, S, 3)` uint8 clip of prepared frames."""

    def __init__(self, model_path: str, spec: ClipModelSpec, threads: int = 0) -> None:
        import onnxruntime as ort

        self.spec = spec
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0: all cores
        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_prob(self, clip: np.ndarray) -> float:
        out = self.session.run(None, {self.input_name: clip_to_nchw_f32(clip, self.spec)})[0]
        return softmax_fight_prob(out)
