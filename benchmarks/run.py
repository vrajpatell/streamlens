"""Reproducible benchmarks. Every number in docs/performance.md comes from this script.

    python benchmarks/run.py                     # all cases whose packages are installed
    python benchmarks/run.py --only runtime,ws   # some cases
    python benchmarks/run.py --quick             # smoke test, not for publication

Results go to ``benchmarks/results/<timestamp>/``: ``raw.json`` with every sample,
``summary.csv``, and ``report.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

import streamlens as sl
from streamlens.demo import classify_shapes
from streamlens.inputs import IterableSource, SyntheticFrames
from streamlens.inputs.base import iterate
from streamlens.profiling.environment import capture_environment
from streamlens.recording import Store
from streamlens.recording.recorder import execute_run
from streamlens.runtime.engine import Executors, StreamSession

ROOT = Path(__file__).parent
FRAME = (480, 640)


class Suite:
    """Collects samples per case. A case may have several variants measured in turn."""

    def __init__(self, quick: bool, soak_seconds: float) -> None:
        self.quick = quick
        self.soak_seconds = soak_seconds
        self.samples: dict[str, dict[str, list[float]]] = {}
        self.facts: dict[str, dict[str, Any]] = {}

    def count(self, full: int) -> int:
        return max(5, full // 20) if self.quick else full

    @property
    def trials(self) -> int:
        return 1 if self.quick else 5

    def add(self, case: str, variant: str, values: list[float]) -> None:
        self.samples.setdefault(case, {}).setdefault(variant, []).extend(values)

    def fact(self, case: str, key: str, value: Any) -> None:
        self.facts.setdefault(case, {})[key] = value


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q))


def frames(count: int) -> list[Any]:
    height, width = FRAME
    source = SyntheticFrames(count, width=width, height=height, seed=1)
    return [item.value for item in source.items()]


async def run_engine(
    target: Any, values: list[Any], *, executors: Executors, **options: Any
) -> float:
    """Milliseconds per item for a whole session."""
    app = sl.App()
    app.stream(
        target, input=options.pop("input", "json"), output=options.pop("output", "json"), name="t"
    )
    config = {"backpressure": "block", "queue_size": 1, **options}
    session = StreamSession(
        app.get("t"), config=sl.RuntimeConfig.build(**config), executors=executors
    )
    async with session:
        started = time.perf_counter()
        await session.run(iterate(IterableSource(values)))
        return (time.perf_counter() - started) * 1000 / len(values)


# -- cases ---------------------------------------------------------------------------------


async def case_runtime(suite: Suite) -> None:
    """Cost the streaming runtime adds to a function call."""
    images, numbers = frames(suite.count(200)), list(range(suite.count(5000)))
    executors = Executors()

    def nothing(value: Any) -> Any:
        return value

    try:
        for _ in range(suite.trials + 1):
            for label, target, values, kinds in (
                ("no-op", nothing, numbers, {}),
                ("shape classifier", classify_shapes, images,
                 {"input": "image", "output": "predictions"}),
            ):  # fmt: skip
                started = time.perf_counter()
                for value in values:
                    target(value)
                direct = (time.perf_counter() - started) * 1000 / len(values)
                inline = await run_engine(
                    target, values, executors=executors, executor="inline", **kinds
                )
                thread = await run_engine(
                    target, values, executors=executors, executor="thread", **kinds
                )
                if _ == 0:
                    continue  # warmup
                suite.add("runtime", f"{label}: direct call", [direct])
                suite.add("runtime", f"{label}: session, inline", [inline])
                suite.add("runtime", f"{label}: session, thread", [thread])
    finally:
        executors.shutdown(wait=False)
    suite.fact("runtime", "sample", "mean time per item of one trial")
    suite.fact("runtime", "items", {"no-op": len(numbers), "shape classifier": len(images)})


async def case_recording(suite: Suite) -> None:
    """Cost of recording a run, with and without the raw inputs (640x480 frames as PNG)."""
    images = frames(suite.count(200))
    app = sl.App()
    app.stream(classify_shapes, input="image", output="predictions", name="shapes")
    config = sl.RuntimeConfig.build(backpressure="block", queue_size=1)
    executors = Executors()

    async def recorded(store: Store, inputs: bool) -> float:
        started = time.perf_counter()
        await execute_run(
            app.get("shapes"), iterate(IterableSource(images)), store=store, name="b",
            config=config, record_inputs=inputs, executors=executors,
        )  # fmt: skip
        return (time.perf_counter() - started) * 1000 / len(images)

    try:
        for trial in range(suite.trials + 1):
            with tempfile.TemporaryDirectory() as directory:
                off = await run_engine(
                    classify_shapes,
                    images,
                    executors=executors,
                    input="image",
                    output="predictions",
                )
                results = await recorded(Store(Path(directory) / "a"), inputs=False)
                full_store = Store(Path(directory) / "b")
                everything = await recorded(full_store, inputs=True)
                size = sum(p.stat().st_size for p in full_store.root.rglob("*") if p.is_file())
            if trial == 0:
                continue
            suite.add("recording", "not recorded", [off])
            suite.add("recording", "results only", [results])
            suite.add("recording", "results and raw frames", [everything])
    finally:
        executors.shutdown(wait=False)
    suite.fact("recording", "sample", "mean time per frame of one trial, including the final flush")
    suite.fact("recording", "bytes_per_frame", round(size / len(images)))


@asynccontextmanager
async def server_process() -> Any:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as store:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py"), str(port), store],
            env={**os.environ, "PYTHONPATH": ""},
        )
        try:
            for _ in range(300):
                try:
                    _, writer = await asyncio.open_connection("127.0.0.1", port)
                    writer.close()
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            else:
                raise RuntimeError("The benchmark server did not start.")
            yield f"ws://127.0.0.1:{port}", process.pid
        finally:
            process.terminate()
            process.wait(10)


async def open_socket(url: str) -> Any:
    from websockets.asyncio.client import connect

    return await connect(url, max_size=None, proxy=None, compression=None)


class Client:
    """The smallest possible protocol client, so that little client time is measured."""

    def __init__(self, socket: Any) -> None:
        self.socket = socket

    @classmethod
    async def open(cls, url: str, stream: str, **start: Any) -> Client:
        client = cls(await open_socket(f"{url}/ws"))
        await client.socket.send(json.dumps({"type": "start", "stream": stream, **start}))
        await client.wait("ready")
        return client

    async def wait(self, *kinds: str) -> dict[str, Any]:
        from streamlens.schemas.protocol import decode_server

        while True:
            raw = await self.socket.recv()
            event = decode_server(raw)[0] if isinstance(raw, bytes) else json.loads(raw)
            kind = event["type"] if isinstance(event, dict) else event.type
            if kind == "error":
                raise RuntimeError(event)
            if kind in kinds:
                return event if isinstance(event, dict) else event.model_dump()

    async def round_trip(self, seq: int, message: str | bytes) -> float:
        started = time.perf_counter()
        await self.socket.send(message)
        while (await self.wait("output"))["seq"] != seq:
            pass
        return (time.perf_counter() - started) * 1000


def image_messages(count: int) -> list[bytes]:
    from streamlens.outputs import codec
    from streamlens.schemas.protocol import InputMessage, encode_frame

    messages = []
    for seq, image in enumerate(frames(count)):
        media_type, body = codec.encode_image(image)
        messages.append(
            encode_frame(InputMessage(type="input", seq=seq, media_type=media_type), body)
        )
    return messages


async def case_ws(suite: Suite) -> None:
    """Round trips over a local WebSocket, client and server in separate processes."""
    count = suite.count(500)
    images = image_messages(count)
    async with server_process() as (url, _):
        for trial in range(suite.trials + 1):
            bare = await open_socket(f"{url}/bare")
            echo = await Client.open(url, "echo")
            shapes = await Client.open(url, "shapes")
            measured: dict[str, list[float]] = {"json": [], "echo": [], "bare": [], "image": []}
            for seq in range(count):
                text = json.dumps({"type": "input", "seq": seq, "data": {"value": seq}})
                for key, message in (("json", text), ("bare", images[seq])):
                    started = time.perf_counter()
                    await bare.send(message)
                    await bare.recv()
                    measured[key].append((time.perf_counter() - started) * 1000)
                measured["echo"].append(await echo.round_trip(seq, text))
                measured["image"].append(await shapes.round_trip(seq, images[seq]))
            for client in (bare, echo.socket, shapes.socket):
                await client.close()
            if trial == 0:
                continue
            suite.add("ws", "small JSON: bare WebSocket echo", measured["json"])
            suite.add("ws", "small JSON: StreamLens echo", measured["echo"])
            suite.add("ws", "640x480 JPEG: bare WebSocket echo", measured["bare"])
            suite.add("ws", "640x480 JPEG: StreamLens, decoded and classified", measured["image"])
    suite.fact("ws", "sample", "one round trip")
    suite.fact("ws", "jpeg_bytes", round(statistics.fmean(map(len, images))))


async def case_clients(suite: Suite) -> None:
    """Concurrent clients, each sending the next frame when its result arrives."""
    count = suite.count(200)
    images = image_messages(count)
    rates: dict[str, list[float]] = {}
    async with server_process() as (url, _):
        for trial in range(suite.trials + 1):
            for clients in (1, 4, 16):
                opened = [await Client.open(url, "shapes") for _ in range(clients)]

                async def drive(client: Client) -> list[float]:
                    return [await client.round_trip(i, images[i]) for i in range(count)]

                started = time.perf_counter()
                results = await asyncio.gather(*(drive(c) for c in opened))
                elapsed = time.perf_counter() - started
                for client in opened:
                    await client.socket.close()
                if trial:
                    name = f"{clients} client{'s' if clients > 1 else ''}"
                    suite.add("clients", name, [v for r in results for v in r])
                    rates.setdefault(name, []).append(clients * count / elapsed)
    suite.fact("clients", "sample", "one round trip of a 640x480 JPEG through the shape classifier")
    suite.fact(
        "clients",
        "results_per_second",
        {k: round(statistics.median(v), 1) for k, v in rates.items()},
    )


async def case_slow_consumer(suite: Suite) -> None:
    """A client that reads 5 events per second while the server produces 60 frames per second."""
    import psutil

    seconds = 5 if suite.quick else 30
    async with server_process() as (url, pid):
        warm = await Client.open(
            url, "frames", source={"type": "synthetic", "options": {"frames": 60}}, options={}
        )
        await warm.wait("ended")
        await warm.socket.close()
        process = psutil.Process(pid)
        before = process.memory_info().rss
        slow = await Client.open(
            url, "frames",
            source={"type": "synthetic", "realtime": True,
                    "options": {"frames": seconds * 60, "fps": 60, "width": 640, "height": 480}},
        )  # fmt: skip
        memory, received, undelivered = [], 0, 0
        started = time.perf_counter()
        while time.perf_counter() - started < seconds - 1:
            event = await slow.wait("output", "metrics", "input", "dropped")
            received += event["type"] == "output"
            undelivered = event.get("undelivered", undelivered) or undelivered
            memory.append((process.memory_info().rss - before) / 2**20)
            await asyncio.sleep(0.2)
        # Catch up without pauses: the newest metrics event tells what was skipped.
        while (event := await slow.wait("metrics", "ended"))["type"] != "ended":
            undelivered = event["undelivered"]
        await slow.socket.close()
    suite.add("slow_consumer", "server memory growth (MiB)", memory)
    suite.fact("slow_consumer", "sample", "resident memory after each event read")
    suite.fact("slow_consumer", "frames_produced", event["counters"]["accepted"])
    suite.fact("slow_consumer", "results_read_while_slow", received)
    suite.fact("slow_consumer", "events_skipped", undelivered)
    suite.fact("slow_consumer", "seconds", seconds)


async def case_soak(suite: Suite) -> None:
    """Server memory during a long session that records nothing."""
    import psutil

    images = image_messages(100)
    from streamlens.schemas.protocol import InputMessage, decode_client, encode_frame

    bodies = [decode_client(m)[1] for m in images]
    memory: list[float] = []
    async with server_process() as (url, pid):
        client = await Client.open(url, "shapes")
        process = psutil.Process(pid)
        started = time.perf_counter()
        seq, next_sample = 0, 0.0
        while (elapsed := time.perf_counter() - started) < suite.soak_seconds:
            header = InputMessage(type="input", seq=seq, media_type="image/jpeg")
            await client.round_trip(seq, encode_frame(header, bodies[seq % 100]))
            seq += 1
            if elapsed >= next_sample:
                memory.append(process.memory_info().rss / 2**20)
                next_sample += 1.0
        await client.socket.close()
    settled = memory[len(memory) // 5 :]
    slope = (
        float(np.polyfit(np.arange(len(settled)), settled, 1)[0]) * 60 if len(settled) > 2 else 0.0
    )
    suite.add("soak", "server resident memory (MiB)", memory)
    suite.fact("soak", "sample", "resident memory once per second")
    suite.fact("soak", "seconds", suite.soak_seconds)
    suite.fact("soak", "frames", seq)
    suite.fact("soak", "growth_mib_per_minute_after_first_fifth", round(slope, 3))


async def case_transport(suite: Suite) -> None:
    """Camera frame to result, FastRTC (WebRTC) against the WebSocket, both at 30 fps.

    All parts share one process and one clock, so capture-to-result time is a true difference.
    """
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import fractions

    import aiortc
    import av
    import fastapi
    import httpx
    import uvicorn

    from streamlens.integrations.fastrtc import create_stream
    from streamlens.outputs import codec
    from streamlens.schemas.protocol import InputMessage, encode_frame

    count = suite.count(600)
    sent: dict[int, float] = {}
    delays: list[float] = []

    def stamped(number: int) -> np.ndarray:
        image = np.zeros((*FRAME, 3), np.uint8)
        for bit in range(12):  # large blocks survive video compression
            if number >> bit & 1:
                image[200:240, bit * 50 : bit * 50 + 40] = 255
        return image

    def read(frame: np.ndarray) -> int:
        bits = [frame[210:230, b * 50 + 10 : b * 50 + 30].mean() > 127 for b in range(12)]
        number = sum(1 << b for b, on in enumerate(bits) if on)
        if number in sent:
            delays.append((time.perf_counter() - sent[number]) * 1000)
        return number

    with tempfile.TemporaryDirectory() as store:
        app = sl.App("transport", store=store)
        app.stream(read, input="image", output="json", name="read")
        host = fastapi.FastAPI(lifespan=None)
        rtc = create_stream(app, "read")
        rtc.mount(host)
        host.mount("/lens", app.asgi())
        server = uvicorn.Server(uvicorn.Config(host, port=0, log_level="error", ws_max_size=2**24))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        base = f"127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"

        class Camera(aiortc.VideoStreamTrack):
            number = 0

            async def recv(self) -> Any:
                pts, base_time = await self.next_timestamp()
                frame = av.VideoFrame.from_ndarray(stamped(Camera.number), format="rgb24")
                sent[Camera.number] = time.perf_counter()
                Camera.number += 1
                frame.pts, frame.time_base = pts, fractions.Fraction(base_time)
                return frame

        peer = aiortc.RTCPeerConnection()
        peer.addTrack(Camera())
        peer.createDataChannel("text")
        sink = aiortc.contrib.media.MediaBlackhole()
        peer.on("track", sink.addTrack)
        await peer.setLocalDescription(await peer.createOffer())
        async with httpx.AsyncClient(trust_env=False) as http:
            offer = {"sdp": peer.localDescription.sdp, "type": "offer", "webrtc_id": "bench"}
            answer = (await http.post(f"http://{base}/webrtc/offer", json=offer)).json()
        await peer.setRemoteDescription(aiortc.RTCSessionDescription(answer["sdp"], answer["type"]))
        await sink.start()
        while Camera.number < count + 60:
            await asyncio.sleep(0.05)
        await peer.close()
        await sink.stop()
        suite.add("transport", "FastRTC", delays[60:])
        suite.fact("transport", "fastrtc_frames_seen", f"{len(delays)} of {Camera.number}")

        sent.clear()
        delays.clear()
        client = await Client.open(f"ws://{base}/lens", "read")
        reader = asyncio.create_task(client.wait("never"))
        started = time.perf_counter()
        for number in range(count + 60):
            await asyncio.sleep(max(0.0, started + number / 30 - time.perf_counter()))
            image = stamped(number)
            sent[number] = time.perf_counter()
            media_type, body = codec.encode_image(image)
            await client.socket.send(
                encode_frame(InputMessage(type="input", seq=number, media_type=media_type), body)
            )
        await asyncio.sleep(0.5)
        reader.cancel()
        await client.socket.close()
        suite.add("transport", "WebSocket, JPEG", delays[60:])
        suite.fact("transport", "websocket_frames_seen", f"{len(delays)} of {count + 60}")
        server.should_exit = True
        await serving
    suite.fact("transport", "sample", "time from frame creation until the processor has read it")


def build_models(directory: Path) -> tuple[Any, Path, Path]:
    """A ViT-Tiny sized classifier with random weights, exported and quantized."""
    import logging

    import torch
    from transformers import ViTConfig, ViTForImageClassification

    from streamlens.integrations.onnx import quantize

    torch.manual_seed(0)
    config = ViTConfig(
        hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
        num_labels=1000,
    )  # fmt: skip
    model = ViTForImageClassification(config).eval()
    original, small = directory / "model.onnx", directory / "model-int8.onnx"

    class Logits(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, pixels: Any) -> Any:
            return self.model(pixels).logits

    logging.disable(logging.WARNING)
    torch.onnx.export(
        Logits().eval(), (torch.zeros(1, 3, 224, 224),), str(original), opset_version=17,
        input_names=["pixels"], output_names=["logits"], dynamo=False,
    )  # fmt: skip
    quantize(original, small)
    logging.disable(logging.NOTSET)
    return model, original, small


async def case_inference(suite: Suite) -> None:
    """One image classifier in PyTorch, ONNX Runtime, and ONNX Runtime with 8-bit weights."""
    import torch

    from streamlens.integrations.onnx import OnnxModel

    threads = max(1, (os.cpu_count() or 2) // 2)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(0)
    pixels = [rng.random((1, 3, 224, 224), np.float32) for _ in range(suite.count(40))]
    with tempfile.TemporaryDirectory() as directory:
        model, original, small = build_models(Path(directory))

        @torch.inference_mode()
        def pytorch(value: np.ndarray) -> np.ndarray:
            return model(torch.from_numpy(value)).logits.numpy()

        variants: dict[str, Callable[[Any], Any]] = {
            "PyTorch, float32": pytorch,
            "ONNX Runtime, float32": OnnxModel(original, threads=threads),
            "ONNX Runtime, int8 weights": OnnxModel(small, threads=threads),
        }
        for trial in range(suite.trials + 1):
            for name, call in variants.items():
                measured = []
                for value in pixels:
                    started = time.perf_counter()
                    call(value)
                    measured.append((time.perf_counter() - started) * 1000)
                if trial:
                    suite.add("inference", name, measured)
        reference = [int(pytorch(v).argmax()) for v in pixels]
        agreement = {
            name: float(
                np.mean(
                    [int(call(v).argmax()) == r for v, r in zip(pixels, reference, strict=True)]
                )
            )
            for name, call in variants.items()
        }
        suite.fact("inference", "file_mib", {
            "float32": round(original.stat().st_size / 2**20, 1),
            "int8": round(small.stat().st_size / 2**20, 1),
        })  # fmt: skip
    suite.fact("inference", "sample", "one 224x224 image")
    suite.fact("inference", "threads", threads)
    suite.fact("inference", "top1_agreement_with_pytorch", agreement)


CASES: dict[str, tuple[Callable[[Suite], Awaitable[None]], str, tuple[str, ...]]] = {
    "runtime": (case_runtime, "Runtime overhead", ()),
    "recording": (case_recording, "Recording", ()),
    "ws": (case_ws, "WebSocket round trip", ("fastapi", "PIL", "websockets")),
    "clients": (case_clients, "Concurrent clients", ("fastapi", "PIL", "websockets")),
    "slow_consumer": (case_slow_consumer, "Slow consumer", ("fastapi", "PIL", "psutil")),
    "transport": (case_transport, "FastRTC and WebSocket", ("fastrtc", "fastapi", "httpx")),
    "inference": (
        case_inference,
        "CPU inference",
        ("torch", "transformers", "onnxruntime", "onnx"),
    ),
    "soak": (case_soak, "Long session", ("fastapi", "PIL", "psutil")),
}

LIMITS = [
    "One shared virtual machine; other tenants can influence every number.",
    "Client and server run on the same machine: no real network, and they compete for CPU.",
    "Synthetic inputs. Inference uses random weights, so agreement between runtimes says "
    "nothing about accuracy on real images.",
    "Compare variants within a table. Numbers from different machines are not comparable.",
]


def rows(suite: Suite) -> list[list[Any]]:
    table = []
    for case, variants in suite.samples.items():
        for variant, values in variants.items():
            table.append(
                [
                    case, variant, len(values),
                    *(percentile(values, q) for q in (50, 95, 99)),
                    min(values), max(values), statistics.pstdev(values),
                ]
            )  # fmt: skip
    return table


def write(suite: Suite, directory: Path, seconds: float, skipped: dict[str, str]) -> None:
    environment = capture_environment()
    environment["cpu_count"] = os.cpu_count()
    environment["machine"] = platform.platform()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "raw.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "quick": suite.quick, "seconds": round(seconds, 1), "skipped": skipped,
                "environment": environment, "facts": suite.facts, "samples": suite.samples,
            },
            indent=1,
        )
    )  # fmt: skip
    header = ["case", "variant", "samples", "p50", "p95", "p99", "min", "max", "std"]
    with (directory / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(
            [f"{cell:.4f}" if isinstance(cell, float) else cell for cell in row]
            for row in rows(suite)
        )
    lines = ["# Benchmark report", ""]
    if suite.quick:
        lines += ["**Smoke test with few samples. Do not quote these numbers.**", ""]
    for case, variants in suite.samples.items():
        function, title, _ = CASES[case]
        unit = "MiB" if any("MiB" in v for v in variants) else "ms"
        lines += [
            f"## {title}", "", (function.__doc__ or "").strip().replace("\n    ", "\n"), "",
            f"| Variant ({unit}) | p50 | p95 | p99 | min | max | samples |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]  # fmt: skip
        for _, variant, count, p50, p95, p99, low, high, _std in rows(suite):
            if _ == case:
                numbers = " | ".join(
                    f"{v:.3f}" if v < 100 else f"{v:.1f}" for v in (p50, p95, p99, low, high)
                )
                lines.append(f"| {variant} | {numbers} | {count} |")
        lines.append("")
        for key, value in suite.facts.get(case, {}).items():
            shown = (
                ", ".join(f"{k} {v}" for k, v in value.items())
                if isinstance(value, dict)
                else value
            )
            lines.append(f"- {key.replace('_', ' ')}: {shown}")
        lines.append("")
    if skipped:
        lines += ["## Not run", "", *(f"- {name}: {why}" for name, why in skipped.items()), ""]
    from streamlens.evaluation.report import environment_markdown

    lines += [
        "## Environment", "", environment_markdown(environment), "", "## Limitations", "",
        *(f"- {limit}" for limit in LIMITS), "",
    ]  # fmt: skip
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


async def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--only", default="", help=f"comma-separated: {', '.join(CASES)}")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--soak-seconds", type=float, default=300.0)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    chosen = [name for name in options.only.split(",") if name] or list(CASES)
    if unknown := set(chosen) - set(CASES):
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
    suite = Suite(options.quick, 5.0 if options.quick else options.soak_seconds)
    skipped: dict[str, str] = {}
    started = time.perf_counter()
    for name in chosen:
        function, title, needs = CASES[name]
        missing = [package for package in needs if find_spec(package) is None]
        if missing:
            skipped[name] = f"needs {', '.join(missing)}"
            continue
        print(f"{title}...", flush=True)
        await function(suite)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    directory = options.output or ROOT / "results" / stamp
    write(suite, directory, time.perf_counter() - started, skipped)
    print(f"Wrote {directory}/report.md" + (f"; skipped {', '.join(skipped)}" if skipped else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
