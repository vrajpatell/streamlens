"""Hugging Face Transformers (``pip install "streamlens-ml[huggingface]"``).

Pipelines work directly as processors: pass one to ``stream``, ``replay``, or ``compare`` and
inputs are converted for it. The helpers here add safer loading defaults, incremental text
generation, and speech recognition over a live audio stream.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from streamlens.core.context import Context
from streamlens.core.types import AudioChunk
from streamlens.errors import ConfigurationError
from streamlens.integrations.hub import (
    COMMIT_HASH,
    fingerprint,
    resolve_commit,
    resolve_model,
    translate_errors,
)
from streamlens.utils import require

#: Pipeline options that may name a second repository.
_PARTS = ("config", "tokenizer", "feature_extractor", "image_processor", "processor")


class PipelineAdapter:
    """Call a pipeline with StreamLens values.

    Transformers accepts PIL images but not NumPy arrays, and resamples audio only when
    torchaudio is installed. This adapter converts frames to PIL and audio chunks to mono at the
    model's own sampling rate.
    """

    def __init__(self, pipeline: Any, **call_options: Any) -> None:
        self.pipeline = pipeline
        self.task: str | None = getattr(pipeline, "task", None)
        self.call_options = call_options
        self.__name__ = _pipeline_name(pipeline)
        self.__streamlens_model__ = describe_pipeline(pipeline)

    def __call__(self, value: Any) -> Any:
        return self.pipeline(self.convert(value), **self.call_options)

    def convert(self, value: Any) -> Any:
        if isinstance(value, AudioChunk):
            extractor = getattr(self.pipeline, "feature_extractor", None)
            rate = getattr(extractor, "sampling_rate", None) or value.sample_rate
            chunk = value.mono().resample(rate)
            return {"raw": chunk.samples, "sampling_rate": rate}
        if isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim in (2, 3):
            image = require("PIL.Image", extra="huggingface", feature="Images", package="Pillow")
            return image.fromarray(value).convert("RGB")
        return value


def _pipeline_name(pipeline: Any) -> str:
    config = getattr(getattr(pipeline, "model", None), "config", None)
    name = getattr(config, "_name_or_path", None)
    if not name:
        return type(pipeline).__name__
    return Path(name).name if Path(name).is_dir() else str(name)


def describe_pipeline(pipeline: Any) -> dict[str, Any]:
    """Provenance of a loaded pipeline: name, task, local fingerprint, dtype, and device.

    Recent Transformers versions do not say which Hub commit was loaded, and guessing from the
    cache could name the wrong one. ``load_pipeline`` resolves the commit before loading.
    """
    model = getattr(pipeline, "model", None)
    config = getattr(model, "config", None)
    info: dict[str, Any] = {
        "name": _pipeline_name(pipeline),
        "type": f"{type(model).__module__}.{type(model).__qualname__}",
        "task": getattr(pipeline, "task", None),
    }
    commit = getattr(config, "_commit_hash", None)
    location = getattr(config, "_name_or_path", None)
    if commit:
        info["revision"] = commit
    elif location and Path(location).is_dir():
        info["revision"] = fingerprint(location)
    for key, value in (
        ("dtype", getattr(model, "dtype", None)),
        ("device", getattr(model, "device", None)),
    ):
        if value is not None:
            info[key] = str(value).removeprefix("torch.")
    return info


def load_pipeline(
    task: str,
    model: str | Path | None = None,
    *,
    revision: str | None = None,
    offline: bool = False,
    allow_remote_code: bool = False,
    allow_pickle: bool = False,
    call_options: dict[str, Any] | None = None,
    **options: Any,
) -> PipelineAdapter:
    """``transformers.pipeline`` with conservative defaults.

    - Weights must be in the safetensors format unless ``allow_pickle=True``.
    - Code from a model repository never runs unless ``allow_remote_code=True``, which also
      requires a full commit hash as ``revision`` so that the reviewed code is what runs.
    - ``offline=True`` uses only the local cache and fails instead of contacting the Hub.

    ``call_options`` are passed on every call, e.g. ``{"top_k": 3}``; other options go to
    ``transformers.pipeline``.
    """
    transformers = require("transformers", extra="huggingface", feature="Transformers pipelines")
    if model is None:
        raise ConfigurationError(
            f"No model was given for '{task}'.",
            hint="Name one explicitly, so that results are reproducible.",
        )
    if "trust_remote_code" in options:
        raise ConfigurationError("Use allow_remote_code instead of trust_remote_code.")
    if allow_remote_code and not (Path(model).is_dir() or COMMIT_HASH.fullmatch(revision or "")):
        raise ConfigurationError(
            "allow_remote_code needs a pinned commit.",
            hint="Review the repository's Python files, then pass revision=<40-character hash>.",
        )
    model_kwargs = {"use_safetensors": not allow_pickle, **options.pop("model_kwargs", {})}
    name, commit = str(model), None
    if not Path(model).is_dir():
        if offline:
            found = resolve_model(name, revision=revision, offline=True)
            model, revision, commit = found.path, None, found.commit
        elif not any(isinstance(options.get(part), str) for part in _PARTS):
            # Load exactly the commit that is recorded. A part from another repository has its
            # own commits, so such a pipeline is loaded as given.
            commit = resolve_commit(name, revision=revision)
            revision = commit or revision
    with translate_errors(name, revision):
        try:
            pipeline = transformers.pipeline(
                task,
                model=str(model),
                revision=revision,
                trust_remote_code=allow_remote_code,
                model_kwargs=model_kwargs,
                **options,
            )
        except (OSError, ValueError) as exc:
            if allow_pickle or "safetensors" not in str(exc):
                raise
            raise ConfigurationError(
                f"{name} has no safetensors weights.",
                hint="Pickle-based weights can run code when loaded. Pass allow_pickle=True "
                "only if you trust their author.",
            ) from exc
    adapter = PipelineAdapter(pipeline, **(call_options or {}))
    if commit:
        adapter.__name__ = name
        adapter.__streamlens_model__.update(name=name, revision=commit)
    return adapter


class TextGenerator:
    """Generate text incrementally: a generator processor yielding pieces as they are decoded.

    Generation runs on its own thread and stops at the next token once the caller cancels.
    ``model`` and ``tokenizer`` are loaded Transformers objects. Prompts use the tokenizer's chat
    template when it has one.
    """

    def __init__(
        self, model: Any, tokenizer: Any, *, max_new_tokens: int = 256, **generation: Any
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.options = {"max_new_tokens": max_new_tokens, **generation}
        name = str(getattr(model.config, "_name_or_path", "") or type(model).__name__)
        local = Path(name).is_dir()
        revision = getattr(model.config, "_commit_hash", None) or (
            fingerprint(name) if local else None
        )
        self.__name__ = Path(name).name if local else name
        self.__streamlens_model__ = {
            "name": self.__name__,
            "type": type(model).__name__,
            "task": "text-generation",
            "params": {k: v for k, v in self.options.items() if isinstance(v, (int, float, str))},
            **({"revision": revision} if revision else {}),
        }

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path,
        *,
        revision: str | None = None,
        offline: bool = False,
        **options: Any,
    ) -> TextGenerator:
        """Load a causal language model with safetensors weights and no remote code."""
        transformers = require("transformers", extra="huggingface", feature="Text generation")
        commit = None
        if not Path(model).is_dir():
            commit = resolve_commit(str(model), revision=revision, offline=offline)
            revision = commit or revision
        common = {"revision": revision, "local_files_only": offline, "trust_remote_code": False}
        with translate_errors(str(model), revision):
            tokenizer = transformers.AutoTokenizer.from_pretrained(str(model), **common)
            loaded = transformers.AutoModelForCausalLM.from_pretrained(
                str(model), use_safetensors=True, **common
            )
        generator = cls(loaded, tokenizer, **options)
        if commit:
            generator.__streamlens_model__["revision"] = commit
        return generator

    def _encode(self, prompt: str) -> dict[str, Any]:
        if getattr(self.tokenizer, "chat_template", None):
            encoded = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        else:
            encoded = self.tokenizer(prompt, return_tensors="pt")
        return dict(encoded.to(self.model.device))

    def __call__(self, prompt: str, ctx: Context) -> Iterator[str]:
        transformers = require("transformers", extra="huggingface", feature="Text generation")
        streamer = transformers.TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        stop = threading.Event()
        failure: list[BaseException] = []

        class Stop(transformers.StoppingCriteria):  # type: ignore[name-defined]
            def __call__(self, input_ids: Any, scores: Any, **_: Any) -> Any:
                import torch

                halted = stop.is_set() or ctx.cancelled
                return torch.full((input_ids.shape[0],), halted, device=input_ids.device)

        def generate(inputs: dict[str, Any]) -> None:
            try:
                self.model.generate(
                    **inputs,
                    **self.options,
                    streamer=streamer,
                    stopping_criteria=transformers.StoppingCriteriaList([Stop()]),
                )
            except BaseException as exc:
                failure.append(exc)
                streamer.end()  # otherwise the reader below would wait forever

        worker = threading.Thread(
            target=generate, args=(self._encode(prompt),), name="streamlens-generate", daemon=True
        )
        worker.start()
        try:
            yield from streamer
        finally:
            stop.set()
            worker.join()
        if failure:
            raise failure[0]


class SpeechRecognizer:
    """Transcribe a live audio stream with a non-streaming speech recognition pipeline.

    Audio accumulates until a pause or until ``window`` seconds. Every ``step`` seconds the
    segment so far is transcribed again, giving a provisional text that may still change; the
    text is final once the segment ends. Items without news return ``None``. For audio files, add
    a pause at the end with ``AudioFile(..., silence=1.0)`` so that the last segment ends too.

    Output: ``{"text", "final", "start", "end"}`` with times in seconds of the audio stream.
    State lives in ``ctx.state``, so one recognizer serves concurrent sessions.
    """

    def __init__(
        self,
        recognizer: Any,
        *,
        step: float = 1.0,
        window: float = 12.0,
        silence: float = 0.6,
        threshold_db: float = -45.0,
    ) -> None:
        if not 0 < step <= window:
            raise ConfigurationError("step must be positive and not longer than window.")
        self.recognizer = (
            PipelineAdapter(recognizer) if hasattr(recognizer, "feature_extractor") else recognizer
        )
        self.step, self.window, self.silence = step, window, silence
        self.threshold = 10 ** (threshold_db / 20)
        self.__name__ = f"speech:{getattr(self.recognizer, '__name__', 'recognizer')}"
        self.__streamlens_model__ = {
            **getattr(self.recognizer, "__streamlens_model__", {"name": self.__name__}),
            "params": {
                "step": step,
                "window": window,
                "silence": silence,
                "threshold_db": threshold_db,
            },
        }

    def __call__(self, chunk: AudioChunk, ctx: Context) -> dict[str, Any] | None:
        state = ctx.state.setdefault(
            "speech", {"parts": [], "at": 0.0, "start": 0.0, "fresh": 0.0, "quiet": 0.0}
        )
        mono = chunk.mono()
        loud = (
            bool(np.sqrt(np.mean(mono.samples**2)) >= self.threshold)
            if len(mono.samples)
            else False
        )
        started = state["at"]
        state["at"] += mono.duration
        if not state["parts"]:
            if not loud:
                return None
            state |= {"start": started, "fresh": 0.0, "quiet": 0.0}
        state["parts"].append(mono.samples)
        state["fresh"] += mono.duration
        state["quiet"] = 0.0 if loud else state["quiet"] + mono.duration
        length = state["at"] - state["start"]
        final = state["quiet"] >= self.silence or length >= self.window
        if not final and state["fresh"] < self.step:
            return None
        state["fresh"] = 0.0
        segment = AudioChunk(np.concatenate(state["parts"]), mono.sample_rate)
        if final:
            state["parts"] = []
        result = self.recognizer(segment)
        text = result["text"] if isinstance(result, dict) else str(result)
        return {
            "text": text.strip(),
            "final": final,
            "start": round(state["start"], 3),
            "end": round(state["at"], 3),
        }
