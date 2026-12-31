"""Pure-numpy YOLO letterbox, head decode, and NMS shared across ONNX / RKNN / TRT."""
from __future__ import annotations

import numpy as np

from violence_core.types import DetectionBox


def letterbox_rgb(
    frame_rgb: np.ndarray,
    input_size: int = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize RGB image keeping aspect ratio into `(input_size, input_size, 3)` uint8."""
    h, w = frame_rgb.shape[:2]
    scale = min(input_size / max(1, h), input_size / max(1, w))
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    pad_x = (input_size - new_w) * 0.5
    pad_y = (input_size - new_h) * 0.5

    if (new_w, new_h) != (w, h):
        try:
            import cv2

            resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            from PIL import Image

            resized = np.asarray(
                Image.fromarray(frame_rgb).resize((new_w, new_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
    else:
        resized = frame_rgb

    canvas = np.full((input_size, input_size, 3), pad_value, dtype=np.uint8)
    top = int(round(pad_y - 0.1))
    left = int(round(pad_x - 0.1))
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, scale, (float(left), float(top))


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Greedy IoU NMS over xyxy boxes."""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= threshold]
    return keep


def decode_yolo_head(
    output: np.ndarray,
    class_names: dict[int, str],
    frame_width: int,
    frame_height: int,
    scale: float,
    pad: tuple[float, float],
    conf_threshold: float = 0.35,
    nms_threshold: float = 0.45,
) -> list[DetectionBox]:
    """Decode `[1, 4+C, N]` or `[1, N, 4+C]` YOLO output into original frame `DetectionBox`es."""
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected YOLO head shape: {np.shape(output)}")
    num_classes = len(class_names)
    expected_c = 4 + num_classes
    if arr.shape[0] != expected_c and arr.shape[1] == expected_c:
        arr = arr.T  # -> (4+C, N)
    elif arr.shape[0] > arr.shape[1] and arr.shape[0] != expected_c:
        arr = arr.T

    if arr.shape[0] < expected_c:
        raise ValueError(f"Expected >= {4 + num_classes} channels, got {arr.shape[0]}")

    cx, cy, w, h = arr[0], arr[1], arr[2], arr[3]
    cls_scores = arr[4 : 4 + num_classes]
    cls_ids = cls_scores.argmax(axis=0)
    scores = cls_scores[cls_ids, np.arange(cls_scores.shape[1])]

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    cx, cy, w, h = cx[mask], cy[mask], w[mask], h[mask]
    scores = scores[mask]
    cls_ids = cls_ids[mask]

    boxes = np.stack((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5), axis=1)

    results: list[DetectionBox] = []
    pad_x, pad_y = pad
    for cid in np.unique(cls_ids):
        cid_int = int(cid)
        if cid_int not in class_names:
            continue
        idx = np.flatnonzero(cls_ids == cid_int)
        keep = nms_xyxy(boxes[idx], scores[idx], nms_threshold)
        for k in keep:
            bx1, by1, bx2, by2 = boxes[idx[k]]
            ox1 = float(np.clip((bx1 - pad_x) / scale, 0.0, frame_width))
            oy1 = float(np.clip((by1 - pad_y) / scale, 0.0, frame_height))
            ox2 = float(np.clip((bx2 - pad_x) / scale, 0.0, frame_width))
            oy2 = float(np.clip((by2 - pad_y) / scale, 0.0, frame_height))
            results.append(
                DetectionBox(
                    class_id=cid_int,
                    label=class_names[cid_int],
                    confidence=float(scores[idx[k]]),
                    x1=ox1,
                    y1=oy1,
                    x2=ox2,
                    y2=oy2,
                )
            )
    results.sort(key=lambda d: d.confidence, reverse=True)
    return results
