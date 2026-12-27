# Performance

Measured on 27 December 2026 with
[`benchmarks/run.py`](https://github.com/vrajpatell/streamlens/blob/main/benchmarks/run.py) on a
shared virtual machine: Intel Xeon at 2.3 GHz, 4 logical cores, 16 GB, no GPU, Linux, Python
3.12.3. All samples and the package versions are in
[`benchmarks/results/2026-12-27-xeon-4core`](https://github.com/vrajpatell/streamlens/tree/main/benchmarks/results/2026-12-27-xeon-4core).

!!! warning "Read these numbers as orders of magnitude"
    One machine, one run of the suite, other tenants on the same hardware, synthetic inputs, and
    client and server competing for the same four cores. Compare rows within a table. Expect
    different numbers on your machine and measure there.

## What the runtime costs

Time per input for a function that does nothing, so that only the overhead remains:

| | Median |
|---|---:|
| Session, `executor="inline"` | 0.04 ms |
| Session, `executor="thread"` (default) | 0.18 ms |

Around the demo classifier, which needs about 7 ms for a 640x480 frame, the overhead is smaller
than the variation between trials (5 trials: 6.9 to 8.7 ms called directly, 7.3 to 7.5 ms in a
threaded session).

## What recording costs

Time per 640x480 frame, including the classifier:

| | Median |
|---|---:|
| Not recorded | 7.4 ms |
| Results only | 8.5 ms |
| Results and raw frames as PNG | 12.3 ms |

Noisy synthetic frames compress badly and take 514 KiB each. Camera frames that arrive as JPEG are
stored as they are, without encoding.

## Round trips over a local WebSocket

| | Median | p95 |
|---|---:|---:|
| Small JSON, bare echo server | 0.16 ms | 0.31 ms |
| Small JSON, StreamLens echo | 0.48 ms | 0.71 ms |
| 640x480 JPEG, bare echo server | 0.15 ms | 0.30 ms |
| 640x480 JPEG, decoded and classified | 9.35 ms | 11.69 ms |

There is no real network here. Over the internet, its latency is likely to dominate.

## Several clients

Each client sends its next frame when the previous result arrives:

| Clients | Results per second | Median round trip | p95 |
|---:|---:|---:|---:|
| 1 | 101 | 9.7 ms | 11.2 ms |
| 4 | 253 | 14.7 ms | 22.3 ms |
| 16 | 263 | 59.4 ms | 85.5 ms |

Four cores are busy with four clients. More clients only wait longer.

## Slow and long-running clients

- A client that read 5 events per second from a 60 fps stream for 30 seconds: server memory grew by
  21 MiB and then stayed flat. 3,168 outdated events were skipped and counted.
- A four-minute session with 25,341 frames: memory settled at 82 MiB and grew by 0.18 MiB per
  minute after the first fifth. Four minutes cannot rule out a slow leak.

## WebRTC and WebSocket

Time from creating a frame until the processor has read it, at 30 fps, within one process:

| | Median | p95 |
|---|---:|---:|
| FastRTC (WebRTC) | 7.5 ms | 9.6 ms |
| WebSocket with JPEG | 3.7 ms | 4.3 ms |

This is the cost of encoding and transport **without a network**, where WebRTC cannot show its
strength: staying fluent when packets get lost.

## CPU inference

An image classifier with random weights, 224x224 pixels, 2 threads:

| | Median | p95 | File |
|---|---:|---:|---:|
| PyTorch | 20.6 ms | 26.3 ms | 21.8 MiB |
| ONNX Runtime | 14.0 ms | 21.0 ms | 21.8 MiB |
| ONNX Runtime, 8-bit weights | 10.6 ms | 12.5 ms | 5.8 MiB |

These figures come from a
[separate run](https://github.com/vrajpatell/streamlens/tree/main/benchmarks/results/2026-12-27-xeon-4core-int8),
made after `quantize` changed to weights that give the same results on processors with and without
VNNI instructions.

The 8-bit model chose the same class as PyTorch for 75% of the 40 inputs. With random weights the
classes are nearly tied, so this says little about a trained model. It does show why quantized
models should be compared on your own data: `python examples/06_cpu_optimization_lab.py --model ...`.

## Repeat the measurements

```bash
uv run --all-extras --with onnx python benchmarks/run.py --output results
```

The full suite takes about ten minutes. `--only ws,recording` selects cases, and `--quick` checks
that everything runs. The output contains `raw.json` with every sample, `summary.csv`, and
`report.md`.

Not measured: GPUs, real networks, browsers other than Chromium, trained models, and sessions of
several hours.
