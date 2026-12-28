"""Server for the TypeScript contract tests. Prints its URL and stops when stdin closes."""

from __future__ import annotations

import sys
import tempfile
from typing import Any

import numpy as np

import streamlens as sl
from streamlens.config import ServerConfig
from streamlens.demo import create_demo_app
from streamlens.server import launch


def main() -> None:
    with tempfile.TemporaryDirectory() as store:
        app = create_demo_app(store=store)

        @app.stream(input="json", output="json")
        def echo(value: Any) -> Any:
            return value

        @app.stream(input="json", output="json", sample_every=2)
        def every_other(value: Any) -> Any:
            return value

        @app.stream(input="json", output="json")
        def fail(value: Any) -> Any:
            raise ValueError("no")

        @app.stream(input="webcam", output="json")
        def size(frame: np.ndarray) -> list[int]:
            return list(frame.shape)

        @app.stream(input="microphone", output="json")
        def peak(chunk: sl.AudioChunk) -> float:
            return float(np.abs(chunk.samples).max())

        config = ServerConfig.build(
            port=0, auth_token="contract", metrics_interval=0.1, heartbeat_interval=0.2
        )
        with launch(app, config, block=False) as handle:  # type: ignore[union-attr]
            print(handle.url, flush=True)
            sys.stdin.read()


if __name__ == "__main__":
    main()
