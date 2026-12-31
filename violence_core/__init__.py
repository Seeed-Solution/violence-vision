"""Pure-Python core logic for violence & fight detection (hardware-agnostic)."""

from .analyzer import ViolenceAnalyzer, has_close_interaction
from .publisher import BatchPublisher, build_payload
from .types import DetectionBox, ViolenceState

__all__ = [
    "BatchPublisher",
    "DetectionBox",
    "ViolenceAnalyzer",
    "ViolenceState",
    "build_payload",
    "has_close_interaction",
]
