# Benchmark report

## CPU inference

One image classifier in PyTorch, ONNX Runtime, and ONNX Runtime with 8-bit weights.

| Variant (ms) | p50 | p95 | p99 | min | max | samples |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch, float32 | 20.636 | 26.323 | 28.050 | 15.281 | 28.508 | 200 |
| ONNX Runtime, float32 | 13.967 | 20.972 | 21.149 | 12.865 | 22.369 | 200 |
| ONNX Runtime, int8 weights | 10.608 | 12.545 | 13.308 | 9.288 | 14.056 | 200 |

- file mib: float32 21.8, int8 5.8
- sample: one 224x224 image
- threads: 2
- top1 agreement with pytorch: PyTorch, float32 1.0, ONNX Runtime, float32 1.0, ONNX Runtime, int8 weights 0.75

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
