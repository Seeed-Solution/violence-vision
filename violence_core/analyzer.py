"""Multi-person proximity interaction filter + temporal debouncer for violence detection."""
from __future__ import annotations

from collections import deque
import math

from .types import DetectionBox, ViolenceState


def _boxes_overlap_or_close(a: DetectionBox, b: DetectionBox, max_dist_px: float) -> bool:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 > ix1 and iy2 > iy1:
        return True
    acx, acy = (a.x1 + a.x2) * 0.5, (a.y1 + a.y2) * 0.5
    bcx, bcy = (b.x1 + b.x2) * 0.5, (b.y1 + b.y2) * 0.5
    return math.hypot(acx - bcx, acy - bcy) <= max_dist_px


def has_close_interaction(persons: list[DetectionBox], frame_width: int, max_dist_pct: float = 18.0) -> bool:
    """Return True when at least two detected persons overlap or are within `max_dist_pct` of width."""
    if len(persons) < 2:
        return False
    max_dist_px = (max_dist_pct / 100.0) * max(1, frame_width)
    for i in range(len(persons)):
        for j in range(i + 1, len(persons)):
            if _boxes_overlap_or_close(persons[i], persons[j], max_dist_px):
                return True
    return False


class ViolenceAnalyzer:
    """Alarm after `min_hits` within `window_size` updates, held for `cooldown_s` of real time."""

    def __init__(
        self,
        window_size: int = 10,
        min_hits: int = 6,
        min_fight_confidence: float = 0.40,
        min_person_confidence: float = 0.35,
        max_dist_pct: float = 18.0,
        require_close_interaction: bool = True,
        cooldown_s: float = 5.0,
    ) -> None:
        if window_size < 1 or min_hits < 1 or min_hits > window_size:
            raise ValueError("Require 1 <= min_hits <= window_size")
        self.window_size = window_size
        self.min_hits = min_hits
        self.min_fight_confidence = min_fight_confidence
        self.min_person_confidence = min_person_confidence
        self.max_dist_pct = max_dist_pct
        self.require_close_interaction = require_close_interaction
        self.cooldown_s = cooldown_s
        self._history: deque[bool] = deque(maxlen=window_size)
        self.reset()

    def reset(self) -> None:
        """Forget hits and any alarm being held."""
        self._history.clear()
        self._consecutive_hits = 0
        self._last_active_ts: float | None = None

    def persons(self, detections: list[DetectionBox]) -> list[DetectionBox]:
        return [d for d in detections if d.label == "person" and d.confidence >= self.min_person_confidence]

    def update(
        self,
        detections: list[DetectionBox],
        frame_width: int,
        timestamp_s: float,
        clip_fight_prob: float | None = None,
    ) -> ViolenceState:
        persons = self.persons(detections)
        fights = [
            d for d in detections if d.label == "fight" and d.confidence >= self.min_fight_confidence
        ]
        close = has_close_interaction(persons, frame_width=frame_width, max_dist_pct=self.max_dist_pct)

        if clip_fight_prob is not None:
            # The caller runs the clip model only after the close-interaction gate passed.
            hit = clip_fight_prob >= self.min_fight_confidence
            max_conf = float(clip_fight_prob) if hit else 0.0
        else:
            # Fallback: single-frame fight boxes gated by close person interaction.
            interaction_ok = (not self.require_close_interaction) or close or (len(persons) == 0 and len(fights) > 0)
            hit = len(fights) > 0 and interaction_ok
            max_conf = max((d.confidence for d in fights), default=0.0)

        self._history.append(hit)
        self._consecutive_hits = self._consecutive_hits + 1 if hit else 0

        hits_in_window = sum(1 for h in self._history if h)
        if hits_in_window >= self.min_hits:
            self._last_active_ts = timestamp_s
            active = True
        elif self._last_active_ts is not None and (timestamp_s - self._last_active_ts) <= self.cooldown_s:
            active = True
        else:
            active = False

        return ViolenceState(
            active=active,
            person_count=len(persons),
            fight_count=len(fights) if clip_fight_prob is None else (1 if hit else 0),
            close_interaction=close,
            max_confidence=round(float(max_conf), 4),
            consecutive_hits=self._consecutive_hits,
        )
