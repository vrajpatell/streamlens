# FAQ

**Does StreamLens send data anywhere?**
No. There is no telemetry. The network is used when *you* load a model or dataset from the Hub,
open the server to others, or publish tracking data. Gradio has its own analytics, which
`create_blocks` disables.

**How does it relate to Gradio?**
Gradio builds interfaces for models. StreamLens records what a stream did and helps to find out why
it changed. Its panels can be placed inside Gradio applications.

**And to FastRTC?**
FastRTC transports audio and video. StreamLens uses it for WebRTC and adds measurement, recording,
and replay.

**And to Trackio, MLflow, or Weights & Biases?**
They compare runs by metrics. StreamLens compares them frame by frame. The built-in Trackio
integration sends the summaries there.

**Does replay guarantee the same outputs?**
It guarantees the same inputs, order, and configuration, and verifies them. See
[why outputs can still differ](guides/replay.md#why-a-replay-can-differ-with-the-same-model).

**Can I use it in production?**
Version 0.1 is an alpha: interfaces can change, and the server is meant for development and
demos. Recording and replay in CI are good first uses.

**Do I need a GPU?**
No. Everything runs on a CPU. StreamLens does not measure GPU memory or synchronize GPU kernels
yet, so GPU stage timings can be misleading.

**How large are recordings?**
Roughly the size of the media. Camera frames are stored as received (JPEG); arrays from Python as
PNG. Use `streamlens sessions prune` to limit the total.

**Why is it called `streamlens-ml` on PyPI?**
The short name belongs to someone else. See [design decisions](decisions.md).
