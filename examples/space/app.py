"""Hugging Face Space: a sample-data tour that needs no camera, plus a live camera tab."""

import tempfile

import gradio as gr
import numpy as np

from streamlens.demo import (
    classify_shapes,
    classify_shapes_fixed,
    create_demo_app,
    draw_boxes,
    regression_scene,
    seed_demo_sessions,
)
from streamlens.integrations.gradio import comparison_panel, live_panel, session_viewer

# Spaces have an ephemeral disk; a temporary store makes that explicit.
app = create_demo_app(store=tempfile.mkdtemp(prefix="streamlens-"))
seed_demo_sessions(app)
FRAMES = [item.value for item in regression_scene(200).items()]


def inspect(position: float) -> tuple[np.ndarray, np.ndarray, str]:
    """Run both versions on one frame of the sample scene."""
    frame = FRAMES[int(position)]
    old, new = classify_shapes(frame), classify_shapes_fixed(frame)
    agree = old[0]["label"] == new[0]["label"]
    verdict = "Both versions agree" if agree else "The versions **disagree**"
    text = f"{verdict}: version 1 sees *{old[0]['label']}*, version 2 sees *{new[0]['label']}*."
    return draw_boxes(frame, old), draw_boxes(frame, new), text


with gr.Blocks(title="StreamLens Regression Detective", analytics_enabled=False) as demo:
    gr.Markdown(
        "# StreamLens Regression Detective\n"
        "Version 2 of this classifier looks fine until the light dims at frame 120."
    )
    with gr.Tab("Sample data"):
        position = gr.Slider(0, len(FRAMES) - 1, value=118, step=1, label="Frame")
        verdict = gr.Markdown()
        with gr.Row():
            first = gr.Image(label="Version 1", interactive=False)
            second = gr.Image(label="Version 2", interactive=False)
        gr.on([demo.load, position.change], inspect, position, [first, second, verdict])
    with gr.Tab("Compare"):
        comparison_panel(app)
    with gr.Tab("Sessions"):
        session_viewer(app)
    with gr.Tab("Live camera"):
        gr.Markdown("Frames are processed in memory and discarded. Nothing is recorded.")
        live_panel(app, "shapes-baseline", max_seconds=60)

if __name__ == "__main__":
    demo.launch()
