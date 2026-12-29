"""ONNX Runtime models as processors (``pip install "streamlens-ml[onnx]"``)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from streamlens.core.context import Context
from streamlens.errors import ConfigurationError
from streamlens.utils import require


class OnnxModel:
    """Run an ONNX file with ONNX Runtime.

    ``preprocess(value)`` returns the input array, or a mapping of input names to arrays.
    ``postprocess(outputs)`` receives the single output array, or the list of all outputs.
    One instance serves concurrent sessions; ONNX Runtime sessions are thread-safe.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        preprocess: Callable[[Any], Any] | None = None,
        postprocess: Callable[[Any], Any] | None = None,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        threads: int | None = None,
        name: str | None = None,
    ) -> None:
        ort = require("onnxruntime", extra="onnx", feature="ONNX models")
        path = Path(path)
        if not path.is_file():
            raise ConfigurationError(f"There is no ONNX model at {path}.")
        available = ort.get_available_providers()
        missing = [p for p in providers if p not in available]
        if missing:
            # ONNX Runtime would fall back silently, which makes measurements misleading.
            raise ConfigurationError(
                f"ONNX Runtime does not provide {', '.join(missing)}.",
                hint=f"Available: {', '.join(available)}.",
            )
        options = ort.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=list(providers))
        self.inputs = [item.name for item in self.session.get_inputs()]
        self.preprocess, self.postprocess = preprocess, postprocess
        self.__name__ = name or path.stem
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        self.__streamlens_model__: dict[str, Any] = {
            "name": self.__name__,
            "type": "onnxruntime",
            "revision": f"sha256-{digest[:12]}",
            "params": {
                "providers": list(self.session.get_providers()),
                "threads": threads,
                "onnxruntime": ort.__version__,
            },
        }

    def __call__(self, value: Any) -> Any:
        prepared = self.preprocess(value) if self.preprocess else value
        if not isinstance(prepared, Mapping):
            if len(self.inputs) != 1:
                raise ConfigurationError(
                    f"The model has {len(self.inputs)} inputs.",
                    hint=f"Return a mapping from preprocess with: {', '.join(self.inputs)}.",
                )
            prepared = {self.inputs[0]: np.asarray(prepared)}
        outputs = self.session.run(None, dict(prepared))
        result = outputs[0] if len(outputs) == 1 else outputs
        return self.postprocess(result) if self.postprocess else result


def quantize(source: str | Path, destination: str | Path) -> Path:
    """Write a copy with 8-bit weights (dynamic quantization, no calibration data needed).

    Weights use 7 of the 8 bits. The full range overflows on x86 processors without VNNI
    instructions, so the same model would give different results on different machines.

    Smaller is not always faster, and accuracy can change: compare both with
    `compare` or `benchmark` on your own data.
    """
    quantization = require("onnxruntime.quantization", extra="onnx", feature="ONNX quantization")
    destination = Path(destination)
    if destination.resolve() == Path(source).resolve():
        raise ConfigurationError("Choose a different file for the quantized model.")
    quantization.quantize_dynamic(
        str(source),
        str(destination),
        weight_type=quantization.QuantType.QInt8,
        reduce_range=True,
    )
    return destination


class OnnxDetector:
    """Find objects in images with a DETR-style detection model, such as YOLOS.

    Returns ``[{"label", "score", "box": {"xmin", "ymin", "xmax", "ymax"}}]`` in pixels of the
    given image, best score first. Usually created by `load_detector`.
    """

    def __init__(
        self,
        model: OnnxModel,
        labels: Mapping[int, str],
        *,
        size: int = 512,
        longest: int | None = None,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
        threshold: float = 0.5,
    ) -> None:
        names = [item.name for item in model.session.get_outputs()]
        if model.inputs != ["pixel_values"] or not {"logits", "pred_boxes"} <= set(names):
            raise ConfigurationError(
                f"'{model.__name__}' is not a supported detection model: it has the inputs "
                f"{', '.join(model.inputs)} and the outputs {', '.join(names)}.",
                hint="It needs the input pixel_values and the outputs logits and pred_boxes. "
                "Wrap other models with OnnxModel(path, preprocess=..., postprocess=...).",
            )
        if size < 32 or not 0 <= threshold < 1:
            raise ConfigurationError(
                "size must be at least 32 pixels, and threshold at least 0 and below 1."
            )
        self.model, self.labels = model, dict(labels)
        self.size, self.longest, self.threshold = size, longest or size * 8 // 3, threshold
        self._mean, self._std = np.array(mean, np.float32), np.array(std, np.float32)
        self._outputs = ["logits", "pred_boxes"]
        self.__name__ = model.__name__
        info = model.__streamlens_model__
        self.__streamlens_model__: dict[str, Any] = {
            **info,
            "task": "object-detection",
            "params": {**info["params"], "size": size, "score_threshold": threshold},
        }

    def __call__(self, image: Any, ctx: Context | None = None) -> list[dict[str, Any]]:
        stage = ctx.stage if ctx else lambda _: nullcontext()
        with stage("prepare image"):
            pixels = self._prepare(image)
        with stage("run model"):
            logits, boxes = self.model.session.run(self._outputs, {"pixel_values": pixels})
        with stage("decode boxes"):
            return self._decode(logits[0], boxes[0], *np.shape(image)[:2])

    def _prepare(self, image: Any) -> Any:
        pil = require("PIL.Image", extra="onnx", feature="Object detection", package="Pillow")
        picture = pil.fromarray(np.asarray(image)).convert("RGB")
        short, long = sorted(picture.size)
        scale = min(self.size / short, self.longest / long)
        shape = [max(16, round(side * scale)) for side in picture.size]
        resized = np.asarray(picture.resize(shape, pil.Resampling.BILINEAR), np.float32) / 255
        return ((resized - self._mean) / self._std).transpose(2, 0, 1)[None]

    def _decode(self, logits: Any, boxes: Any, height: int, width: int) -> list[dict[str, Any]]:
        odds = np.exp(logits - logits.max(axis=-1, keepdims=True))
        # The last class means "no object".
        scores = (odds / odds.sum(axis=-1, keepdims=True))[:, :-1]
        best, score = scores.argmax(axis=-1), scores.max(axis=-1)
        found = np.flatnonzero(score > self.threshold)
        centers, sides = boxes[:, :2], boxes[:, 2:]
        corners = np.concatenate([centers - sides / 2, centers + sides / 2], axis=1)
        corners = np.rint(np.clip(corners, 0, 1) * [width, height, width, height]).astype(int)
        return [
            {
                "label": self.labels.get(int(best[i]), str(best[i])),
                "score": float(score[i]),
                "box": dict(
                    zip(("xmin", "ymin", "xmax", "ymax"), map(int, corners[i]), strict=True)
                ),
            }
            for i in found[np.argsort(-score[found], kind="stable")]
        ]


def load_detector(
    model: str | Path,
    *,
    quantized: bool = False,
    file: str | None = None,
    revision: str | None = None,
    size: int | None = None,
    threshold: float = 0.5,
    threads: int | None = None,
    providers: Sequence[str] = ("CPUExecutionProvider",),
    offline: bool = False,
) -> OnnxDetector:
    """Load an object detection model from the Hub or from a local directory.

    It reads ``config.json``, ``preprocessor_config.json``, and one ONNX file, by default
    ``onnx/model.onnx``, or ``onnx/model_quantized.onnx`` with ``quantized=True``. None of them
    can run code of the repository, and PyTorch is not needed. Tested with ``Xenova/yolos-tiny``.

    ``size`` is the length in pixels to which the shorter side of an image is scaled. Smaller is
    faster but misses small objects. ``offline=True`` uses only the local cache.
    """
    file = file or ("onnx/model_quantized.onnx" if quantized else "onnx/model.onnx")
    commit = None
    if Path(model).is_dir():
        paths = [Path(model) / name for name in ("config.json", "preprocessor_config.json", file)]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise ConfigurationError(f"There is no {', '.join(missing)}.")
    else:
        hub = require("huggingface_hub", extra="onnx", feature="Models from the Hub")
        errors = require("huggingface_hub.errors", extra="onnx", feature="Models from the Hub")
        from streamlens.integrations.hub import resolve_commit, translate_errors

        commit = resolve_commit(str(model), revision=revision, offline=offline)
        paths = []
        for name in ("config.json", "preprocessor_config.json", file):
            with translate_errors(str(model), revision):
                try:
                    path = hub.hf_hub_download(
                        str(model), name, revision=commit or revision, local_files_only=offline
                    )
                except errors.LocalEntryNotFoundError:
                    raise
                except errors.EntryNotFoundError as exc:
                    raise ConfigurationError(
                        f"{model} has no file '{name}'.",
                        hint="load_detector needs a repository with ONNX files.",
                    ) from exc
            paths.append(Path(path))
    config, processing = (json.loads(path.read_text(encoding="utf-8")) for path in paths[:2])
    edges = processing.get("size")
    if not isinstance(edges, dict) or "shortest_edge" not in edges:
        raise ConfigurationError(
            f"'{model}' prepares images in a way that load_detector does not support.",
            hint="Wrap it with OnnxModel(path, preprocess=..., postprocess=...).",
        )
    size = size or int(edges["shortest_edge"])
    longest = edges.get("longest_edge")
    variant = Path(file).stem.removeprefix("model").strip("_")
    name = Path(model).resolve().name if Path(model).is_dir() else str(model)
    if variant:
        name = f"{name} ({variant})"
    network = OnnxModel(paths[2], providers=providers, threads=threads, name=name)
    if commit:
        network.__streamlens_model__["params"]["commit"] = commit
    return OnnxDetector(
        network,
        {int(key): str(value) for key, value in config.get("id2label", {}).items()},
        size=size,
        longest=round(longest * size / edges["shortest_edge"]) if longest else None,
        mean=processing.get("image_mean", (0.485, 0.456, 0.406)),
        std=processing.get("image_std", (0.229, 0.224, 0.225)),
        threshold=threshold,
    )


def draw_detections(image: Any, predictions: Any) -> Any:
    """Draw every box with its label and score. Pass it as ``render=`` to a stream."""
    pil = require("PIL.Image", extra="onnx", feature="Drawing boxes", package="Pillow")
    drawing = require("PIL.ImageDraw", extra="onnx", feature="Drawing boxes", package="Pillow")
    picture = pil.fromarray(np.asarray(image)).convert("RGB")
    draw = drawing.Draw(picture)
    line = max(2, min(picture.size) // 200)
    size = max(11, min(picture.size) // 28)
    # Best score last, so that it lies on top.
    for prediction in reversed(predictions or []):
        box = prediction.get("box")
        if not isinstance(box, Mapping):
            continue
        x0, y0, x1, y1 = (box[key] for key in ("xmin", "ymin", "xmax", "ymax"))
        if x1 <= x0 or y1 <= y0:
            continue
        draw.rectangle((x0, y0, x1, y1), outline=(245, 180, 40), width=line)
        score = prediction.get("score")
        text = str(prediction["label"]) + (f" {score:.2f}" if score is not None else "")
        text = text.encode("latin-1", "replace").decode("latin-1")  # all the font can show
        top = max(0, y0 - size - 4)
        label = draw.textbbox((x0 + 3, top + 1), text, font_size=size)
        draw.rectangle((x0, top, label[2] + 3, top + size + 4), fill=(245, 180, 40))
        draw.text((x0 + 3, top + 1), text, fill=(20, 20, 20), font_size=size)
    return np.asarray(picture)
