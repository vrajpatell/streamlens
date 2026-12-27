# Experiment tracking

```bash
pip install "streamlens-ml[tracking]"
```

<!-- needs: trackio -->
```python
import streamlens as sl


@sl.stream(input="json", output="json")
def double(value):
    return value * 2


sl.launch(tracking=True)
```

Every session becomes one [Trackio](https://github.com/gradio-app/trackio) run with frame rate,
latency percentiles, drops, errors, and memory. Trackio stores runs on this machine;
`trackio show` displays them. They are published only if you choose so:

<!-- needs: trackio -->
```python
from streamlens.integrations.trackio import TrackioTracker


def tracker():
    return TrackioTracker("my-project", space_id="your-name/your-space")  # uploads


sl.launch(tracking=tracker)
```

`log_comparison(report, project="...")` stores a `sl.compare` report as one run per model.

Tracking is best effort. If the tracker fails, the error is logged once and streaming continues.

## Other trackers

A tracker is any object with `start(name, config)`, `log(metrics, step)`, and `finish()`. Pass a
function that creates one per session, or publish it as a [plugin](plugins.md) and use
`tracking="name"`.
