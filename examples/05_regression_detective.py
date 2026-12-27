"""Regression Detective: find the exact frame where a new model version goes wrong.

    python examples/05_regression_detective.py

Two versions of a classifier agree on a bright scene. At frame 120 the light dims and the new
version, which uses a fixed threshold, loses the shape. A demo on a bright desk would never show
it; replaying a recorded session does.
"""

from pathlib import Path

import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed, draw_boxes, regression_scene


def investigate(report_path: Path | None = None) -> sl.RegressionReport:
    # 1. Record the version you trust. Inputs are stored, so the run can be repeated exactly.
    baseline = sl.App("detective").stream(
        classify_shapes, input="video", output="predictions", render=draw_boxes
    )
    with sl.record("detective-baseline", tags=["example"]) as recording:
        session = recording.run(
            baseline, source=regression_scene(), input="video", output="predictions"
        )

    # 2. Replay the same inputs through the candidate.
    result = session.replay(classify_shapes_fixed)
    report = result.report
    first = report.first_divergence
    print(f"Verdict: {report.verdict}")
    if first is None:
        print("Both versions agree on every frame.")
        return report
    print(f"First divergence: frame {first.seq} - {first.message}")

    # 3. Step through the frames around it.
    with session.step(classify_shapes_fixed) as stepper:
        stepper.seek(first.seq - 1)
        for _ in range(3):
            new, old = stepper.next(), stepper.original()
            labels = [frame.output[0]["label"] for frame in (old, new)]
            print(f"  frame {new.seq}: {labels[0]:<8} -> {labels[1]}")

    if report_path is not None:
        result.save(report_path)
        print(f"Report written to {report_path}")
    print(f"Open it in the dashboard: streamlens serve, then Replay, session {session.id}")
    return report


if __name__ == "__main__":
    investigate(Path("regression-report.md"))
