"""Token-by-token text generation with time to first token, tokens per second, and cancellation.

    pip install "streamlens-ml[ui,huggingface]"
    python examples/04_streaming_text.py --model HuggingFaceTB/SmolLM2-135M-Instruct

Without ``--model`` a scripted reply shows the same streaming behaviour offline.
"""

import argparse
import asyncio
from collections.abc import AsyncIterator

import streamlens as sl


async def scripted(prompt: str, ctx: sl.Context) -> AsyncIterator[str]:
    """Not a language model: repeats the prompt, one word at a time."""
    for word in ["You", "wrote:", *prompt.split()]:
        if ctx.cancelled:
            return
        await asyncio.sleep(0.05)
        yield word + " "


def build(
    model: str | None = None, *, revision: str | None = None, offline: bool = False
) -> sl.App:
    app = sl.App("Streaming text")
    # Text must arrive completely, so requests wait in line instead of replacing each other.
    options = {"input": "text", "output": "text", "backpressure": "block"}
    app.stream(scripted, name="scripted", **options)
    if model:
        from streamlens.integrations.transformers import TextGenerator

        generator = TextGenerator.from_pretrained(
            model, revision=revision, offline=offline, max_new_tokens=200
        )
        app.stream(generator, name="generate", timeout=120, **options)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Hub id or local directory")
    parser.add_argument("--revision")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    build(args.model, revision=args.revision, offline=args.offline).launch()
