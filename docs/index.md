# StreamLens

**Find out what your real-time model did, and why it changed.**

StreamLens is a local-first Python toolkit for applications that process video, audio, or text as
it arrives. It runs your function on a live stream, records what happened, replays it through
another version, and shows the first frame where the results differ.

![Replay debugger](images/replay-dark.png)

```python
import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed, regression_scene

with sl.record("baseline") as recording:
    session = recording.run(classify_shapes, source=regression_scene(), output="predictions")

result = session.replay(classify_shapes_fixed)
print(result.report.verdict, result.first_divergence)  # regression 120
```

- **Build**: one decorator connects a Python function to a camera, a microphone, or text.
- **Observe**: latency per stage, drops, and errors, live in the browser.
- **Record**: inputs, outputs, timing, versions; raw camera and microphone data only with consent.
- **Replay**: the same inputs through new code, frame by frame.
- **Measure**: comparisons and benchmarks that state their limits.

Everything runs on your machine. There is no account and no telemetry.

[Install](getting-started/install.md){ .md-button .md-button--primary }
[Five-minute quickstart](getting-started/quickstart.md){ .md-button }

!!! note "Alpha"
    Version 0.1 is the first release. Interfaces may change before 1.0.
