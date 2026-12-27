# Model comparison

Generated 2026-12-27T12:15:51.096+00:00. 300 inputs, 3 trial(s), 3 warmup item(s) excluded. Latency is processing time per item without queueing. Peak memory covers the whole process, including models loaded earlier.

| model | p50 ms | p95 ms | p99 ms | items/s | peak MB | errors | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.495 | 0.841 | 1.550 | 1270.4 | 117 | 0 | 100.0% |
| candidate | 0.468 | 0.944 | 1.758 | 1157.6 | 117 | 0 | 40.0% |

## candidate vs baseline

**Verdict: regression**

- 180 of 300 outputs differ, first at frame 120 (detection 'square' disappeared)
- accuracy fell from 100.0% to 40.0%

| Measure | Value |
| --- | --- |
| Compared frames | 300 |
| Divergent frames | 180 |
| Changed labels | 180 |
| New errors | 0 |
| Dropped (baseline / candidate) | 0 / 0 |
| Not comparable | 0 |
| Largest confidence change | 0.0000 |

| Processing time | p50 ms | p90 ms | p95 ms | p99 ms | samples |
| --- | --- | --- | --- | --- | --- |
| baseline | 0.494 | 0.535 | 0.565 | 0.745 | 300 |
| candidate | 0.471 | 0.597 | 0.699 | 1.282 | 300 |

First 20 of 180 divergent frames:

| Frame | Kind | Change |
| --- | --- | --- |
| 120 | label | detection 'square' disappeared |
| 121 | label | detection 'square' disappeared |
| 122 | label | detection 'square' disappeared |
| 123 | label | detection 'square' disappeared |
| 124 | label | detection 'square' disappeared |
| 125 | label | detection 'square' disappeared |
| 126 | label | detection 'square' disappeared |
| 127 | label | detection 'square' disappeared |
| 128 | label | detection 'square' disappeared |
| 129 | label | detection 'square' disappeared |
| 130 | label | detection 'square' disappeared |
| 131 | label | detection 'square' disappeared |
| 132 | label | detection 'square' disappeared |
| 133 | label | detection 'square' disappeared |
| 134 | label | detection 'square' disappeared |
| 135 | label | detection 'square' disappeared |
| 136 | label | detection 'square' disappeared |
| 137 | label | detection 'square' disappeared |
| 138 | label | detection 'square' disappeared |
| 139 | label | detection 'square' disappeared |


| Environment |  |
| --- | --- |
| CPU | Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical cores) |
| Memory | 15.7 GB |
| Operating system | Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39 |
| Python | 3.12.3 |
| StreamLens | 0.1.0a1 |
| Packages | numpy 2.5.5, pydantic 2.12.3, pillow 11.3.0, av 19.1.0, fastapi 0.163.2, uvicorn 0.58.0 |
