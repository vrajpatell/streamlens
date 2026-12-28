# StreamLens

**Find out what your real-time model did, and why it changed.**

StreamLens is a local-first Python toolkit for machine learning applications that process video,
audio, or text as it arrives. It runs your function on a live stream, records what happened,
replays it through another version, and shows the first frame where the results differ.

![Replay debugger showing the first frame where two model versions disagree](https://raw.githubusercontent.com/vrajpatell/streamlens/main/docs/images/replay-dark.png)

> **Alpha.** Not on PyPI yet; interfaces may change before 1.0. The unrelated PyPI package
> `streamlens` is a different project. This one will be published as `streamlens-ml`.

## Try it

You need Python 3.11+ and Node.js 22+ (to build the dashboard once).

```bash
git clone https://github.com/vrajpatell/streamlens.git && cd streamlens
npm ci && npm run build
pip install ".[ui]"
streamlens demo
```

The demo works offline, without a camera or a model download. Open **Replay** to see how a new
classifier version starts to fail at frame 120.

## Stream a function

```python
import streamlens as sl


@sl.stream(input="webcam", output="json")
def brightness(frame):
    return {"mean": float(frame.mean())}


sl.launch()
```

Cameras, microphones, text, files, and datasets as input. Functions, `async` functions, generators,
classes, and [Transformers pipelines](https://github.com/vrajpatell/streamlens/blob/main/docs/tutorials/hugging-face.md)
as processors.

## Debug a change

```python
import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed, regression_scene

with sl.record("baseline") as recording:
    session = recording.run(classify_shapes, source=regression_scene(), output="predictions")

result = session.replay(classify_shapes_fixed)
result.show()
```

```text
classify_shapes_fixed vs baseline: REGRESSION
  - 180 of 300 outputs differ, first at frame 120 (detection 'square' disappeared)
  - accuracy fell from 100.0% to 40.0%
```

The same check from a terminal or CI exits with status 3 on a regression:

```bash
streamlens replay baseline --app new_version.py
```

## What it does

- **Bounded by design.** Every queue has a limit and a drop policy. Dropped frames are counted and
  recorded, not hidden.
- **Honest measurements.** Percentiles per stage, warmup, repeated trials, hardware in every report.
  No accuracy without labels, no one-way latency across unsynchronized clocks.
- **Reasons, not only differences.** `result.investigate()` measures what the changed frames have
  in common, corrects it, and runs the model again to see whether that was the cause.
- **Faithful replay.** Inputs are verified by hash. Tolerances decide what counts as a change.
- **Private.** No telemetry. Raw camera and microphone data is stored only with consent.
- **Small core.** NumPy and Pydantic. Everything else is optional.

| Works with | |
|---|---|
| Hugging Face Transformers, Hub, Datasets | Pipelines, safe loading, evaluation on datasets |
| Gradio and FastRTC | Panels in your interface, WebRTC transport |
| Trackio | Local experiment tracking |
| ONNX Runtime | CPU models and 8-bit weights |
| MCP | Read-only access for coding agents |
| TypeScript | `@streamlens/client` for your own web page |

StreamLens reproduces inputs, not mathematics: a nondeterministic model can still give different
outputs. [What replay guarantees](https://github.com/vrajpatell/streamlens/blob/main/docs/guides/replay.md#why-a-replay-can-differ-with-the-same-model).

## Learn more

- [Five-minute quickstart](https://github.com/vrajpatell/streamlens/blob/main/docs/getting-started/quickstart.md)
  and [installation](https://github.com/vrajpatell/streamlens/blob/main/docs/getting-started/install.md)
- [Examples](https://github.com/vrajpatell/streamlens/blob/main/examples/README.md)
- [Documentation](https://github.com/vrajpatell/streamlens/blob/main/docs/index.md),
  [architecture](https://github.com/vrajpatell/streamlens/blob/main/docs/architecture.md),
  [performance](https://github.com/vrajpatell/streamlens/blob/main/docs/performance.md)
- [Contributing](https://github.com/vrajpatell/streamlens/blob/main/CONTRIBUTING.md),
  [roadmap](https://github.com/vrajpatell/streamlens/blob/main/docs/community/roadmap.md),
  [security](https://github.com/vrajpatell/streamlens/blob/main/SECURITY.md)

Apache License 2.0.
