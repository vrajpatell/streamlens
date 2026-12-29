"""Find objects with a real detection model, next to its 8-bit version.

    pip install "streamlens-ml[ui,onnx]"
    python examples/12_object_detection.py

The first run downloads YOLOS-tiny (Apache-2.0, about 36 MB for both versions); later runs work
with ``--offline``. PyTorch is not needed.

In the dashboard choose the stream ``detector``, set "Compare with" to ``detector-8bit``, pick your
camera or a video file, and press Start. Frames are processed in memory and never stored unless you
record a session and agree to it.

8-bit weights make the file much smaller. Whether they are also faster depends on the processor,
and some answers change, so measure both on your own machine and your own pictures.
"""

import argparse

import streamlens as sl
from streamlens.demo import classify_shapes, draw_boxes

MODEL = "Xenova/yolos-tiny"
REVISION = "4c9a10a995f309a4183e74e0f5e9963418e7462d"


def build(
    model: str | None = None,
    *,
    revision: str | None = None,
    size: int = 320,
    threshold: float = 0.5,
    offline: bool = False,
) -> sl.App:
    app = sl.App("Object detection")
    if model is None:
        app.stream(
            classify_shapes,
            input="webcam",
            output="predictions",
            name="shapes",
            description="Finds circles, squares, and triangles. No download.",
            render=draw_boxes,
        )
        return app

    from streamlens.integrations.onnx import draw_detections, load_detector

    for name, quantized in (("detector", False), ("detector-8bit", True)):
        app.stream(
            load_detector(
                model,
                quantized=quantized,
                revision=revision,
                size=size,
                threshold=threshold,
                offline=offline,
            ),
            input="webcam",
            output="predictions",
            name=name,
            description=f"{model}, {'8-bit' if quantized else 'full'} weights",
            render=draw_detections,
        )
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL, help="Hub id or local directory")
    parser.add_argument("--revision", help="commit hash, for reproducible runs")
    parser.add_argument("--size", type=int, default=320, help="shorter image side in pixels")
    parser.add_argument("--threshold", type=float, default=0.5, help="lowest score to report")
    parser.add_argument("--offline", action="store_true", help="use only cached files")
    args = parser.parse_args()
    revision = args.revision or (REVISION if args.model == MODEL else None)
    build(
        args.model,
        revision=revision,
        size=args.size,
        threshold=args.threshold,
        offline=args.offline,
    ).launch()
