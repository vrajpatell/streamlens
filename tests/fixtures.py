"""The deterministic regression fixture shared by integration, server, and browser tests."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

import streamlens as sl
from streamlens.demo import classify_shapes

FRAMES = 300
SEED = 1234
DIVERGES_AT = 120


def frames(count: int = FRAMES) -> sl.SyntheticFrames:
    return sl.SyntheticFrames(count, seed=SEED)


def baseline(frame: np.ndarray) -> list[dict[str, Any]]:
    return classify_shapes(frame)


def candidate(frame: np.ndarray, ctx: sl.Context) -> list[dict[str, Any]]:
    """Identical to the baseline except for a controlled change from frame 120 on."""
    predictions = classify_shapes(frame)
    if ctx.seq >= DIVERGES_AT:
        predictions[0] = {**predictions[0], "label": f"not-{predictions[0]['label']}"}
    return predictions


class SlowConsumer:
    """Baseline with a fixed delay, to overload a session on purpose."""

    def __init__(self, delay: float = 0.02) -> None:
        self.delay = delay

    def __call__(self, frame: np.ndarray) -> list[dict[str, Any]]:
        time.sleep(self.delay)
        return baseline(frame)
