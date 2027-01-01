"""RKNN Lite backend for the temporal violence classifier (RK3576 / RK3588)."""
from __future__ import annotations

import numpy as np

from violence_core.model_spec import ClipModelSpec

from .clip_preprocess import clip_to_nhwc_u8, softmax_fight_prob
from .rknn_common import init_rknn_runtime


class RknnClipClassifier:
    """Predict fight probability from a `(T, S, S, 3)` uint8 clip of prepared frames."""

    def __init__(self, model_path: str, spec: ClipModelSpec, core_mask: int | str | None = None) -> None:
        self.spec = spec
        self.rknn = init_rknn_runtime(model_path, core_mask=core_mask)

    def predict_prob(self, clip: np.ndarray) -> float:
        out = self.rknn.inference(inputs=[clip_to_nhwc_u8(clip, self.spec)], data_format="nhwc")
        if out is None:  # RKNNLite logs the reason, for example a wrong input size
            raise RuntimeError("RKNN inference failed")
        return softmax_fight_prob(out[0])

    def close(self) -> None:
        self.rknn.release()
