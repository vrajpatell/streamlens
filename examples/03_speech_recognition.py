"""Live speech recognition from the microphone or an audio file.

    pip install "streamlens-ml[ui,audio,huggingface]"
    python examples/03_speech_recognition.py --model openai/whisper-tiny.en
    python examples/03_speech_recognition.py --model openai/whisper-tiny.en --file speech.wav

Whisper does not stream by itself: ``SpeechRecognizer`` transcribes the current segment again
every second and marks the text as final after a pause. The ``voice-activity`` stream works
offline without a model.
"""

import argparse
import math

import numpy as np

import streamlens as sl


def voice_activity(chunk: sl.AudioChunk) -> dict[str, object]:
    """Loudness of the chunk and whether it is likely speech."""
    samples = chunk.mono().samples
    level = 20 * math.log10(max(float(np.sqrt(np.mean(samples**2))), 1e-6))
    return {"level_db": round(level, 1), "speaking": level > -45}


def build(
    model: str | None = None, *, revision: str | None = None, offline: bool = False
) -> sl.App:
    app = sl.App("Speech recognition")
    app.stream(voice_activity, input="microphone", output="json", name="voice-activity")
    if model:
        from streamlens.integrations.transformers import SpeechRecognizer, load_pipeline

        pipeline = load_pipeline(
            "automatic-speech-recognition", model, revision=revision, offline=offline
        )
        # A late transcript is useless, but losing audio is worse: keep a longer queue.
        app.stream(
            SpeechRecognizer(pipeline),
            input="microphone",
            output="json",
            name="transcribe",
            queue_size=64,
        )
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Hub id or local directory")
    parser.add_argument("--revision")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--file", help="transcribe an audio file instead of the microphone")
    args = parser.parse_args()
    app = build(args.model, revision=args.revision, offline=args.offline)
    if args.file:
        stream = app.get("transcribe" if args.model else "voice-activity")
        with sl.record("speech-file") as recording:
            source = sl.AudioFile(args.file, chunk_seconds=0.1, silence=1.0)
            session = recording.run(stream, source=source)
        for frame in session.frames():
            if frame.output and frame.output.get("final", True):
                print(frame.output)
    else:
        app.launch()
