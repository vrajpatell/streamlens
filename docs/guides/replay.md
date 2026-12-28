# Replay

A replay feeds the recorded inputs to a function and compares its outputs with the recorded ones.

```python
import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed, regression_scene

with sl.record("replay-guide") as recording:
    session = recording.run(classify_shapes, source=regression_scene(), output="predictions")

result = session.replay(classify_shapes_fixed)
result.save("report.md")
```

## Ways to replay

| Goal | Call |
|---|---|
| As fast as possible | `session.replay(model)` |
| With the original timing | `session.replay(model, mode="original")` |
| Slower or faster | `session.replay(model, mode="original", speed=0.5)` |
| Part of the session | `session.replay(model, start=100, end=140)` |
| One frame at a time | `session.step(model)` |
| Different preprocessing | `session.replay(model, preprocess=[stage])` |
| Different limits, to reproduce drops | `session.replay(model, mode="original", queue_size=1, backpressure="drop_oldest")` |

A replay is recorded as a session of its own, linked to the original. Pass `record=False` to keep
only the comparison.

## The report

```python
report = result.report
report.verdict  # "match", "changed", "regression", or "inconclusive"
report.reasons  # why, in words
report.first_divergence  # frame, kind of difference, both outputs
report.divergent_ranges  # [(120, 299)]
report.latency.median_ratio  # 1.0 means equally fast
report.input_mismatches  # 0, or the comparison is not reliable
```

Latency compares processing time without waiting in the queue, so a fast replay and a live
recording are comparable. It counts as a regression only above 25% **and** 0.5 ms, over at least
20 frames. Even so, timing on a busy machine is noisy: confirm it with `sl.benchmark`.

## Tolerances

```python
from streamlens import Tolerance

result = session.replay(
    classify_shapes_fixed, tolerance=Tolerance(confidence=0.1, box_iou=0.75, absolute=1e-3)
)
```

Labels must match exactly, scores within `confidence`, boxes by overlap, text exactly, and numbers
within `absolute` or `relative`.

## Custom comparison

```python
def same_top_label(baseline, candidate):
    return baseline[0]["label"] == candidate[0]["label"]


result = session.replay(classify_shapes_fixed, comparator=same_top_label)
```

A comparator returns `True` for equal, `False` or a message for different, or an `sl.Difference`.

## Why a replay can differ with the same model

StreamLens reproduces the inputs, their order, the configuration, and the seeds of `random` and
NumPy. It cannot make a model deterministic. Common causes of small differences:

- GPU kernels and multi-threaded CPU math that add numbers in varying order;
- another library version, instruction set, or hardware;
- frameworks with their own random state, such as PyTorch: call `torch.manual_seed` in `setup`;
- sampling in text generation: use `do_sample=False`;
- state that depends on wall-clock time, or on frames that were dropped live;
- lossy media: a live JPEG frame is stored as received, so decoders of different Pillow versions
  can differ by one brightness step.

Replay the *original* model first. If that is not a `match`, choose tolerances above its own
variation before judging a new one.
