"""Demo server with a fresh store and a few awkward streams, for the browser tests."""

from __future__ import annotations

import sys
import tempfile
import time
from typing import Any

import streamlens as sl
from streamlens.config import ServerConfig
from streamlens.demo import create_demo_app, seed_demo_sessions
from streamlens.server import launch


def main() -> None:
    with tempfile.TemporaryDirectory() as store:
        app = create_demo_app(store=store)

        @app.stream(input="json", output="json")
        def reciprocal(value: Any) -> float:
            """Fails for zero."""
            return 1 / value

        @app.stream(input="webcam", output="json")
        def slow(frame: Any) -> list[int]:
            """Takes 80 ms per frame."""
            time.sleep(0.08)
            return list(frame.shape)

        @app.stream(input="audio", output="json")
        def chunk_length(chunk: sl.AudioChunk) -> float:
            """Length of the chunk in seconds."""
            return chunk.duration

        @app.stream(input="microphone", output="audio")
        def echo_audio(chunk: sl.AudioChunk) -> sl.AudioChunk:
            """Returns the audio unchanged."""
            return chunk

        seed_demo_sessions(app)
        config = ServerConfig.build(port=int(sys.argv[1]), demo_mode=True, max_sessions=16)
        launch(app, config)


if __name__ == "__main__":
    main()
