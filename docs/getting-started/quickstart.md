# Five-minute quickstart

You will see a regression that a quick manual test would miss, then stream your own function.
Nothing here needs a camera, a download, or a network connection. [Install](install.md) with the
`ui` extra first.

## 1. Start the demo

```bash
streamlens demo
```

Your browser opens the dashboard. On **Playground**, choose `shapes-baseline` and press
**Start**: the server generates frames, classifies the shape in each, and draws the result.

## 2. Find the regression

Open **Replay**. The demo recorded 300 frames with `shapes-baseline` and replayed the same frames
through `shapes-candidate`, a newer version. The page jumps to the first frame where they
disagree:

- the verdict is *regression*, first divergence at **frame 120**;
- the note on that frame says the scene gets darker there;
- press <kbd>←</kbd> and <kbd>→</kbd> to step through the frames around it, <kbd>n</kbd> to
  jump to the next change.

The candidate uses a fixed brightness threshold. On a well-lit desk both versions look the same.

## 3. Stream your own function

Save this as `app.py`:

```python
import streamlens as sl


@sl.stream(input="webcam", output="json")
def brightness(frame):
    """Average brightness of the picture."""
    return {"mean": float(frame.mean())}


sl.launch()
```

```bash
streamlens run app.py
```

In the playground choose the *Generated* source to try it without a camera, or *Camera* to use
yours.

## 4. Record and replay from Python

```python
import streamlens as sl


def count_bright(frame):
    return int((frame > 200).sum())


def count_bright_v2(frame):
    return int((frame > 210).sum())


with sl.record("bright-pixels") as recording:
    session = recording.run(count_bright, source="synthetic:frames=50")

result = session.replay(count_bright_v2)
result.show()
```

## Next

- [Track down a regression](../tutorials/regression-detective.md) in your own model
- [Use a Hugging Face model](../tutorials/hugging-face.md)
- [How streams work](../guides/streams.md): backpressure, timeouts, state
