"""Traffic intelligence: count vehicles on video, forecast the volume, and flag changes.

Combines StreamLens with the forecasting parts of OpenTrace ML, an alpha library that is not on
PyPI:

    pip install "streamlens-ml[ui]"
    pip install "opentrace-ml @ git+https://github.com/vrajpatell/opentrace-ml.git"
    python examples/07_traffic_intelligence/app.py --check   # offline, prints a comparison
    python examples/07_traffic_intelligence/app.py           # dashboard

All data is synthetic: a drawn road and a simulated daily traffic curve. Without OpenTrace ML the
vehicle counter and a seasonal rule still work; the learned forecaster is left out.
"""

import argparse
import math
from collections import deque
from collections.abc import Iterator
from datetime import datetime, timedelta
from importlib.util import find_spec
from typing import Any

import numpy as np

import streamlens as sl
from streamlens.demo import draw_boxes

START = datetime(2025, 1, 6)
#: Hour at which a closure elsewhere starts to divert traffic onto this road.
DETOUR = 24 * 21


class RoadCamera:
    """Vehicles moving along two lanes, as seen from above. The label is the true count."""

    kind = "video"
    description = "synthetic road"

    def __init__(self, frames: int = 200, seed: int = 0) -> None:
        self.frames, self.seed = frames, seed

    def items(self) -> Iterator[sl.InputItem]:
        rng = np.random.default_rng(self.seed)
        cars = [(lane, float(rng.uniform(0, 160)), float(rng.uniform(1, 3))) for lane in (0, 1)
                for _ in range(2)]  # fmt: skip
        for index in range(self.frames):
            image = np.full((120, 160, 3), 45, np.uint8)
            image[58:62, ::16] = 200
            visible = 0
            occupied: dict[int, list[float]] = {0: [], 1: []}
            for lane, start, speed in cars:
                x = (start + speed * index) % 190 - 24
                if any(abs(x - other) < 28 for other in occupied[lane]) or not 0 <= x <= 136:
                    continue  # hidden behind another vehicle or outside the picture
                occupied[lane].append(x)
                top, left = 20 + lane * 60, int(x)
                image[top : top + 20, left : left + 24] = (220, 220, 230)
                visible += 1
            yield sl.InputItem(image, timestamp=index / 15, label=visible)


def count_vehicles(frame: np.ndarray) -> list[dict[str, Any]]:
    """Find bright vehicle-sized regions per lane. A stand-in for a trained detector."""
    found = []
    for top in (20, 80):
        lane = frame[top : top + 20].mean(axis=(0, 2)) > 120
        edges = np.flatnonzero(np.diff(np.concatenate([[False], lane, [False]]).astype(int)))
        for left, right in edges.reshape(-1, 2):
            if right - left >= 8:
                box = {"xmin": int(left), "ymin": top, "xmax": int(right), "ymax": top + 20}
                found.append({"label": "vehicle", "score": 1.0, "box": box})
    return found


def hourly_volumes(hours: int = 24 * 28, seed: int = 0) -> list[dict[str, Any]]:
    """Four simulated weeks with rush hours, quieter weekends, and a detour after three."""
    rng = np.random.default_rng(seed)
    rows = []
    for hour in range(hours):
        time = START + timedelta(hours=hour)
        rush = sum(math.exp(-((time.hour - peak) ** 2) / 6) for peak in (8, 17))
        level = (120 + 900 * rush) * (0.6 if time.weekday() >= 5 else 1.0)
        if hour >= DETOUR:
            level *= 1.8
        volume = max(0.0, level + float(rng.normal(0, 25)))
        rows.append({"time": time.isoformat(), "volume": round(volume, 1)})
    return rows


class SeasonalForecast:
    """Expect the volume of the same hour yesterday."""

    def setup(self) -> None:
        self.day: deque[float] = deque(maxlen=24)

    def process(self, row: dict[str, Any]) -> dict[str, Any]:
        expected = self.day[0] if len(self.day) == 24 else None
        self.day.append(row["volume"])
        return _result(expected, row["volume"], False)


class LearnedForecast:
    """OpenTrace ML's online forecaster, with Page-Hinkley change detection.

    Step size and detector limits were chosen on this simulated curve. Real counters need their own.
    """

    def setup(self) -> None:
        from opentrace_ml import OnlineTrafficForecaster, PageHinkleyDetector

        self.model = OnlineTrafficForecaster(
            lags=24,
            step_size=0.5,
            drift_detector=PageHinkleyDetector(delta=50.0, threshold=1500.0, min_samples=48),
        )
        self.seen = 0

    def process(self, row: dict[str, Any], ctx: sl.Context) -> dict[str, Any]:
        expected = self.model.predict(row["time"]) if self.seen > 24 else None
        events = len(self.model.drift_events)
        self.model.update(row["time"], row["volume"])
        self.seen += 1
        changed = len(self.model.drift_events) > events
        if changed:
            ctx.annotate(f"Traffic pattern changed around {row['time']}")
        return _result(expected, row["volume"], changed)


def _result(expected: float | None, actual: float, changed: bool) -> dict[str, Any]:
    error = None if expected is None else round(abs(expected - actual), 1)
    forecast = None if expected is None else round(expected, 1)
    return {"actual": actual, "forecast": forecast, "error": error, "pattern_changed": changed}


def build() -> sl.App:
    app = sl.App("Traffic intelligence")
    app.stream(count_vehicles, input="video", output="predictions", name="vehicles",
               render=draw_boxes)  # fmt: skip
    app.stream(SeasonalForecast, input="json", output="json", name="forecast-seasonal")
    if find_spec("opentrace_ml") is not None:
        app.stream(LearnedForecast, input="json", output="json", name="forecast-learned")
    return app


def check() -> dict[str, float]:
    """Run everything offline and return the mean absolute forecast error per method."""
    app = build()
    with sl.record("traffic-camera") as recording:
        session = recording.run(app.get("vehicles"), source=RoadCamera())
    correct = sum(len(f.output) == f.label for f in session.frames())
    print(f"Vehicle count correct in {correct} of {len(session)} synthetic frames")

    errors: dict[str, float] = {}
    for name in app.streams:
        if not name.startswith("forecast"):
            continue
        with sl.record(f"traffic-{name}") as recording:
            session = recording.run(app.get(name), source=hourly_volumes())
        # Normal operation only, without the first week, in which history is still collected.
        normal = session.frames(start=24 * 7, end=DETOUR)
        errors[name] = float(np.mean([frame.output["error"] for frame in normal]))
        print(f"{name}: mean absolute error {errors[name]:.0f} vehicles per hour")
        for note in session.annotations():
            print(f"  {note.text}, {(note.seq or 0) - DETOUR} hours after the detour began")
    if "forecast-learned" not in errors:
        print("forecast-learned: skipped, OpenTrace ML is not installed (see the file header)")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run offline without the dashboard")
    if parser.parse_args().check:
        check()
    else:
        build().launch()
