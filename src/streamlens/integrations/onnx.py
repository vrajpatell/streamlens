"""ONNX Runtime models as processors (``pip install "streamlens-ml[onnx]"``)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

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
        self.__streamlens_model__ = {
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
