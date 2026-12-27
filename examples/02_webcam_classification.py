"""Webcam classification with a Hugging Face model, next to an offline baseline.

    pip install "streamlens-ml[ui,huggingface]"
    python examples/02_webcam_classification.py --model google/mobilenet_v2_1.0_224

The first run downloads the model; later runs work with ``--offline``. Without ``--model`` only
the built-in shape classifier is available. Frames are processed in memory and never stored
unless you record a session and agree to it in the dashboard.
"""

import argparse

import streamlens as sl
from streamlens.demo import classify_shapes, draw_boxes


def build(
    model: str | None = None, *, revision: str | None = None, offline: bool = False
) -> sl.App:
    app = sl.App("Webcam classification")
    app.stream(
        classify_shapes,
        input="webcam",
        output="predictions",
        name="shapes",
        description="Finds circles, squares, and triangles. No download.",
        render=draw_boxes,
    )
    if model:
        from streamlens.integrations.transformers import load_pipeline

        app.stream(
            load_pipeline("image-classification", model, revision=revision, offline=offline),
            input="webcam",
            output="predictions",
            name="model",
            description=f"Hugging Face model {model}",
        )
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Hub id or local directory")
    parser.add_argument("--revision", help="commit hash, for reproducible runs")
    parser.add_argument("--offline", action="store_true", help="use only cached files")
    args = parser.parse_args()
    build(args.model, revision=args.revision, offline=args.offline).launch()
