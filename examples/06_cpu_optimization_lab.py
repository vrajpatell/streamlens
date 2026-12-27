"""CPU optimization lab: PyTorch, ONNX Runtime, and 8-bit weights on the same inputs.

    pip install "streamlens-ml[huggingface,onnx]" onnx
    python examples/06_cpu_optimization_lab.py --model google/mobilenet_v2_1.0_224

Prints latency, throughput, memory, and - often skipped - how much the answers changed. Without
``--model`` it uses a small network with random weights: its speed is real, its answers are not
meaningful, and the output says so.
"""

import argparse
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import streamlens as sl
from streamlens.integrations.onnx import OnnxModel, quantize


def load(model: str | None, revision: str | None = None) -> tuple[Any, int]:
    import torch
    from transformers import AutoModelForImageClassification, ViTConfig, ViTForImageClassification

    if model:
        network = AutoModelForImageClassification.from_pretrained(
            model, revision=revision, use_safetensors=True, trust_remote_code=False
        )
        size = getattr(network.config, "image_size", 224)
        return network.eval(), size if isinstance(size, int) else size[0]
    torch.manual_seed(0)
    config = ViTConfig(
        image_size=64, patch_size=8, hidden_size=96, num_hidden_layers=4,
        num_attention_heads=3, intermediate_size=192, num_labels=10,
    )  # fmt: skip
    return ViTForImageClassification(config).eval(), 64


def lab(model: str | None = None, *, revision: str | None = None, frames: int = 60, trials: int = 3,
        directory: Path | None = None) -> sl.ComparisonReport:  # fmt: skip
    import torch

    network, size = load(model, revision)
    names = getattr(network.config, "id2label", {})

    def prepare(frame: np.ndarray) -> np.ndarray:
        rows = np.arange(size) * frame.shape[0] // size
        columns = np.arange(size) * frame.shape[1] // size
        resized = frame[rows][:, columns].astype(np.float32) / 127.5 - 1.0
        return resized.transpose(2, 0, 1)[None]

    def decode(logits: np.ndarray) -> list[dict[str, Any]]:
        scores = np.exp(logits[0] - logits[0].max())
        scores /= scores.sum()
        best = np.argsort(-scores)[:3]
        return [{"label": str(names.get(int(i), i)), "score": float(scores[i])} for i in best]

    @torch.inference_mode()
    def pytorch(frame: np.ndarray) -> list[dict[str, Any]]:
        return decode(network(torch.from_numpy(prepare(frame))).logits.numpy())

    class Logits(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = network

        def forward(self, pixels: Any) -> Any:
            return self.network(pixels).logits

    with tempfile.TemporaryDirectory() as temporary:
        folder = directory or Path(temporary)
        folder.mkdir(parents=True, exist_ok=True)
        original = folder / "model.onnx"
        torch.onnx.export(
            Logits().eval(), (torch.zeros(1, 3, size, size),), str(original),
            input_names=["pixels"], output_names=["logits"], opset_version=17, dynamo=False,
        )  # fmt: skip
        small = quantize(original, folder / "model-int8.onnx")
        sizes = {p.name: p.stat().st_size / 2**20 for p in (original, small)}
        threads = torch.get_num_threads()
        options = {"preprocess": prepare, "postprocess": decode, "threads": threads}
        report = sl.compare(
            {
                "pytorch": pytorch,
                "onnx": OnnxModel(original, **options),
                "onnx-int8": OnnxModel(small, **options),
            },
            dataset=[item.value for item in sl.SyntheticFrames(frames).items()],  # without labels
            output="predictions",
            trials=trials,
        )
    report.show()
    print("\nFile size: " + ", ".join(f"{name} {mib:.1f} MiB" for name, mib in sizes.items()))
    if not model:
        print("Random weights: compare the speed, not the predictions.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", help="image classification model on the Hub or a local directory"
    )
    parser.add_argument("--revision")
    parser.add_argument("--keep", type=Path, help="directory for the exported files")
    parser.add_argument("--report", type=Path, help="write the comparison as .md or .json")
    args = parser.parse_args()
    result = lab(args.model, revision=args.revision, directory=args.keep)
    if args.report:
        result.save(args.report)
