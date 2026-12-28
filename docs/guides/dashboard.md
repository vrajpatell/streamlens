# Dashboard

```bash
streamlens run app.py     # your application
streamlens demo           # built-in sample data
streamlens serve          # recorded sessions only
```

The address is `http://127.0.0.1:7860`. All pages work offline and show data from this server
only. In demo mode a label says so.

| Page | Use it to |
|---|---|
| **Playground** | Run a stream on the camera, microphone, text, or generated data; see drops, latency, and errors as they happen |
| **Sessions** | Find, inspect, annotate, verify, export, import, and delete recordings |
| **Replay** | Compare two runs frame by frame, starting at the first difference, and [test possible causes](replay.md#investigate-a-change) |
| **Compare** | Measure several streams on the same recorded inputs |
| **Performance** | See percentiles per stage and past benchmark results |
| **Console** | Follow server events, errors, and tracebacks |

![Playground running the shape classifier](../images/playground-dark.png)

## Keyboard

| Key | Replay page |
|---|---|
| <kbd>←</kbd> <kbd>→</kbd> | Previous, next frame (<kbd>Shift</kbd>: ten frames) |
| <kbd>n</kbd> <kbd>p</kbd> | Next, previous difference |
| <kbd>Space</kbd> | Play or pause |

## What the latency numbers mean

- **Round trip**: from sending an input in the browser until its result arrives, on the browser's
  clock.
- **Total**: from the server accepting the input until the result is ready, on the server's clock.
- **Queue**, **Preprocess**, **Inference**, **Postprocess**: parts of the total.

Browser and server clocks are not synchronized, so StreamLens never shows a one-way network time.
