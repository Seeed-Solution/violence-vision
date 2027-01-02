"""Settings that belong to a clip model: how its input is sampled and when its output is an alarm.

One JSON file sits next to the weights and is shared by every format of the same model:
`violence_clip_mbv3.json` describes `violence_clip_mbv3.onnx`, `.engine`, `.rk3576.rknn` and
`.rk3588.rknn`. Training, export, evaluation and deployment all read it.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

SCHEMA = "violence.clip-model/1"
_CHOICES = {"view": ("full_frame",), "resize": ("stretch", "letterbox")}


@dataclass(frozen=True)
class ClipModelSpec:
    """Model input: `(1, frames*3, size, size)` RGB. Model output: logits `[non_fight, fight]`."""

    frames: int
    interval_s: float
    size: int
    view: str
    resize: str
    mean: tuple[float, float, float]  # on the 0-255 scale
    std: tuple[float, float, float]
    min_fight_confidence: float
    window_size: int
    min_hits: int
    require_close_interaction: bool | None = None  # None: the board config decides

    def __post_init__(self) -> None:
        for name, allowed in _CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r} is not supported (expected one of {allowed})")
        for name in ("frames", "size", "window_size", "min_hits"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.min_hits > self.window_size:
            raise ValueError("min_hits must not exceed window_size")
        if not all(map(math.isfinite, (self.interval_s, *self.mean, *self.std))):
            raise ValueError("interval_s, mean and std must be finite numbers")
        if self.interval_s <= 0:
            raise ValueError("interval_s must be positive")
        if not 0 < self.min_fight_confidence <= 1:
            raise ValueError("min_fight_confidence must be in (0, 1]")
        if len(self.mean) != 3 or len(self.std) != 3 or min(self.std) <= 0:
            raise ValueError("mean and std need three values, std above zero")

    @property
    def decision(self) -> dict[str, float | int | bool]:
        """The `ViolenceAnalyzer` arguments owned by the model."""
        owned = {
            "min_fight_confidence": self.min_fight_confidence,
            "window_size": self.window_size,
            "min_hits": self.min_hits,
        }
        if self.require_close_interaction is not None:
            owned["require_close_interaction"] = self.require_close_interaction
        return owned


def load_spec(path: str | Path) -> ClipModelSpec:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError(f"schema must be {SCHEMA!r}, got {data.get('schema')!r}")
        fields = {**data["input"], **data["decision"]}
        gate = fields.get("require_close_interaction", True)
        if type(gate) is not bool:
            raise ValueError(f"require_close_interaction must be true or false, got {gate!r}")
        return ClipModelSpec(**{**fields, "mean": tuple(fields["mean"]), "std": tuple(fields["std"])})
    except KeyError as exc:
        raise ValueError(f"{path}: {exc} is missing") from exc
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def spec_path_for(model_path: str | Path) -> Path:
    """`x.onnx`, `x.engine`, `x.rk3588.rknn` -> `x.json` in the same directory."""
    p = Path(model_path)
    return p.with_name(re.sub(r"\.rk\d{4}$", "", p.stem) + ".json")


def load_spec_for(model_path: str | Path) -> ClipModelSpec:
    path = spec_path_for(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; every clip model needs its settings file next to the weights")
    return load_spec(path)
