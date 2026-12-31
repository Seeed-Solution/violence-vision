"""RKNN Lite backend for 8-frame temporal violence classifier (RK3576 / RK3588)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .clip_preprocess import ClipFrameBuffer, softmax_fight_prob, stack_clip_frames_nhwc_u8
from .rknn_common import init_rknn_runtime


class RknnClipClassifier:
    """Predict fight probability on RKNN NPU from 8 RGB frames `(1, 24, 224, 224)`."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 224,
        core_mask: int | str | None = None,
    ) -> None:
        self.rknn = init_rknn_runtime(model_path, core_mask=core_mask)
        self.input_size = input_size

    def predict_prob(
        self,
        frames_rgb: ClipFrameBuffer | Sequence[np.ndarray],
        crop_xyxy: tuple[float, float, float, float] | None = None,
    ) -> float:
        if isinstance(frames_rgb, ClipFrameBuffer):
            blob_nhwc = frames_rgb.stack_nhwc_u8(crop_xyxy=crop_xyxy, size=self.input_size)
        else:
            blob_nhwc = stack_clip_frames_nhwc_u8(
                frames_rgb, size=self.input_size, crop_xyxy=crop_xyxy
            )
        out = self.rknn.inference(inputs=[blob_nhwc], data_format="nhwc")[0]
        return softmax_fight_prob(out)

    def close(self) -> None:
        self.rknn.release()
