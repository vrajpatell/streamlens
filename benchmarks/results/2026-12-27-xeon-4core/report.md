# Benchmark report

## Runtime overhead

Cost the streaming runtime adds to a function call.

| Variant (ms) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| no-op: direct call | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 5 |
| no-op: session, inline | 0.040 | 0.040 | 0.040 | 0.039 | 0.040 | 5 |
| no-op: session, thread | 0.178 | 0.188 | 0.189 | 0.166 | 0.189 | 5 |
| shape classifier: direct call | 7.273 | 8.436 | 8.632 | 6.855 | 8.681 | 5 |
| shape classifier: session, inline | 7.003 | 9.150 | 9.506 | 6.906 | 9.594 | 5 |
| shape classifier: session, thread | 7.419 | 7.469 | 7.476 | 7.314 | 7.477 | 5 |

- sample: mean time per item of one trial
- items: no-op 5000, shape classifier 200

## Recording

Cost of recording a run, with and without the raw inputs (640x480 frames as PNG).

| Variant (ms) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| not recorded | 7.431 | 7.644 | 7.673 | 7.106 | 7.680 | 5 |
| results only | 8.451 | 8.782 | 8.845 | 7.682 | 8.860 | 5 |
| results and raw frames | 12.316 | 12.874 | 12.897 | 11.128 | 12.903 | 5 |

- sample: mean time per frame of one trial, including the final flush
- bytes per frame: 526553

## WebSocket round trip

Round trips over a local WebSocket, client and server in separate processes.

| Variant (ms) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| small JSON: bare WebSocket echo | 0.161 | 0.309 | 0.431 | 0.116 | 1.256 | 2500 |
| small JSON: StreamLens echo | 0.483 | 0.707 | 0.952 | 0.324 | 3.310 | 2500 |
| 640x480 JPEG: bare WebSocket echo | 0.152 | 0.300 | 0.483 | 0.107 | 2.202 | 2500 |
| 640x480 JPEG: StreamLens, decoded and classified | 9.351 | 11.691 | 13.621 | 8.460 | 18.113 | 2500 |

- sample: one round trip
- jpeg bytes: 28953

## Concurrent clients

Concurrent clients, each sending the next frame when its result arrives.

| Variant (ms) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| 1 client | 9.733 | 11.190 | 13.425 | 9.007 | 15.647 | 1000 |
| 4 clients | 14.739 | 22.309 | 25.917 | 8.765 | 34.482 | 4000 |
| 16 clients | 59.385 | 85.532 | 96.639 | 9.237 | 120.7 | 16000 |

- sample: one round trip of a 640x480 JPEG through the shape classifier
- results per second: 1 client 100.8, 4 clients 253.3, 16 clients 262.5

## Slow consumer

A client that reads 5 events per second while the server produces 60 frames per second.

| Variant (MiB) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| server memory growth (MiB) | 20.383 | 21.327 | 21.354 | 14.379 | 21.355 | 145 |

- sample: resident memory after each event read
- frames produced: 1800
- results read while slow: 71
- events skipped: 3168
- seconds: 30

## FastRTC and WebSocket

Camera frame to result, FastRTC (WebRTC) against the WebSocket, both at 30 fps.

All parts share one process and one clock, so capture-to-result time is a true difference.

| Variant (ms) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| FastRTC | 7.469 | 9.553 | 10.969 | 6.411 | 15.580 | 600 |
| WebSocket, JPEG | 3.707 | 4.294 | 5.054 | 3.099 | 10.353 | 600 |

- fastrtc frames seen: 660 of 660
- websocket frames seen: 660 of 660
- sample: time from frame creation until the processor has read it

## CPU inference

One image classifier in PyTorch, ONNX Runtime, and ONNX Runtime with 8-bit weights.

| Variant (ms) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch, float32 | 16.898 | 26.725 | 27.098 | 15.761 | 28.466 | 200 |
| ONNX Runtime, float32 | 14.135 | 21.350 | 25.991 | 13.233 | 26.143 | 200 |
| ONNX Runtime, int8 weights | 10.082 | 14.490 | 15.684 | 9.215 | 18.687 | 200 |

- file mib: float32 21.8, int8 5.8
- sample: one 224x224 image
- threads: 2
- top1 agreement with pytorch: PyTorch, float32 1.0, ONNX Runtime, float32 1.0, ONNX Runtime, int8 weights 0.775

## Long session

Server memory during a long session that records nothing.

| Variant (MiB) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| server resident memory (MiB) | 82.219 | 82.730 | 82.734 | 74.273 | 82.734 | 240 |

- sample: resident memory once per second
- seconds: 240.0
- frames: 25341
- growth mib per minute after first fifth: 0.18

## Environment

| Environment |  |
| --- | --- |
| CPU | Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical cores) |
| Memory | 15.7 GB |
| Operating system | Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39 |
| Python | 3.12.3 |
| StreamLens | 0.1.0a1 |
| Packages | numpy 2.5.5, pydantic 2.14.4, pillow 11.3.0, av 19.1.0, fastapi 0.163.2, uvicorn 0.58.0, torch 2.16.0, torchvision 0.29.2, transformers 5.27.1, datasets 5.2.0, huggingface-hub 2.8.0, onnxruntime 1.32.0, gradio 5.23.1, fastrtc 0.0.34, trackio 0.47.1 |

## Limitations

- One shared virtual machine; other tenants can influence every number.
- Client and server run on the same machine: no real network, and they compete for CPU.
- Synthetic inputs. Inference uses random weights, so agreement between runtimes says nothing about accuracy on real images.
- Compare variants within a table. Numbers from different machines are not comparable.
