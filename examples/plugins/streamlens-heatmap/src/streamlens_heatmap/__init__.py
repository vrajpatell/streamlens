"""A renderer that shows a 2-D score map, such as depth or attention, over the input image."""

from __future__ import annotations

from typing import Any

import numpy as np

from streamlens.plugins import Plugin

#: Dark violet through orange to light yellow; brightness rises evenly, so it also works in gray.
_STOPS = np.array([[22, 11, 57], [120, 28, 109], [212, 72, 66], [251, 155, 6], [252, 255, 164]])


def heatmap(input: Any, output: Any) -> np.ndarray:
    """Blend ``output`` (H x W, any range) over ``input`` (an RGB image)."""
    scores = np.asarray(output, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"The heatmap renderer needs a 2-D output, not shape {scores.shape}.")
    low, high = float(np.nanmin(scores)), float(np.nanmax(scores))
    level = np.nan_to_num((scores - low) / (high - low) if high > low else np.zeros_like(scores))
    rows = np.arange(input.shape[0]) * scores.shape[0] // input.shape[0]
    columns = np.arange(input.shape[1]) * scores.shape[1] // input.shape[1]
    position = level[rows][:, columns] * (len(_STOPS) - 1)
    lower = np.minimum(position.astype(int), len(_STOPS) - 2)
    fraction = (position - lower)[..., None]
    colors = _STOPS[lower] * (1 - fraction) + _STOPS[lower + 1] * fraction
    return (input[..., :3] * 0.4 + colors * 0.6).astype(np.uint8)


plugin = Plugin(
    name="heatmap",
    version="0.1.0",
    description="Overlay 2-D scores on the input image",
    renderers={"heatmap": heatmap},
)
