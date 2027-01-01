from pathlib import Path

import cv2
import numpy as np
import pytest

from violence_core.model_spec import load_spec

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def spec():
    return load_spec(ROOT / "model_specs" / "violence_clip_mbv3.json")


@pytest.fixture
def scene():
    """`scene(i)`: textured RGB frame, different for every i and asymmetric in color and position."""
    base = np.random.default_rng(0).integers(40, 200, (36, 64, 3), np.uint8)
    base = cv2.resize(base, (640, 360), interpolation=cv2.INTER_CUBIC)
    base[..., 0] //= 2

    def make(i: int) -> np.ndarray:
        return np.roll(base, (3 * i, 7 * i), axis=(0, 1))

    return make
