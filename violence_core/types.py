"""Shared data types for violence-vision core."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionBox:
    """Single detection emitted by any backend in original frame pixel space."""

    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def center_pct(self, frame_width: int, frame_height: int) -> tuple[float, float]:
        cx = (self.x1 + self.x2) * 0.5
        cy = (self.y1 + self.y2) * 0.5
        cx_pct = max(0.0, min(100.0, (cx / max(1, frame_width)) * 100.0))
        cy_pct = max(0.0, min(100.0, (cy / max(1, frame_height)) * 100.0))
        return round(cx_pct, 2), round(cy_pct, 2)


@dataclass(frozen=True)
class ViolenceState:
    """Debounced violence alarm state over a sliding window."""

    active: bool = False
    person_count: int = 0
    fight_count: int = 0
    close_interaction: bool = False
    max_confidence: float = 0.0
    consecutive_hits: int = 0
