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

## Investigate a change

`result.investigate()`, or `baseline.investigate(candidate)` for two recorded sessions, looks for
the reason of a difference:

```python
why = result.investigate()
why.suspicions  # possible causes, most likely first
why.patterns  # frames grouped by what changed
why.factors  # input properties that differ between changed and unchanged frames
why.classes  # which of the baseline's answers changed
why.settings  # model, configuration, and package versions that differ
why.limits  # what could not be examined
why.save("why.md")
```

It uses no language model and downloads nothing. There are three steps:

1. **Measure.** StreamLens measures up to about 200 changed and 200 unchanged inputs: brightness,
   contrast, and sharpness of images; loudness, clipping, and length of audio; length and
   characters of text; numbers in JSON objects and tensors; and the baseline's score.
2. **Suspect.** A property that clearly separates the two groups becomes a suspicion. So does an
   answer of the baseline that nearly always changes, a package version, or a slower stage.
3. **Test.** For brightness, contrast, and loudness, it brings the property of up to 40 changed
   frames to the level of the unchanged ones and runs the candidate again. If the baseline's
   answers return, and the opposite adjustment breaks unchanged frames, the test is *supported*.

A suspicion without a supported test is a correlation. In a recording, light, motion, and the
scene often change together, and only one of them may matter. A test is *inconclusive* if the
candidate does not repeat its own recorded output for single frames, for instance because it
remembers earlier ones. Even a supported test names the property that matters, not the line of
code. If nothing stands out, the report says so.

`result.investigate()` tests with the replayed model. For two recorded sessions, pass the
candidate's function: `baseline.investigate(candidate, model=new_version)`. On the command line,
that is `streamlens investigate BASELINE CANDIDATE --app APP.PY`.

## Tolerances

```python
from streamlens import Tolerance

result = session.replay(
    classify_shapes_fixed, tolerance=Tolerance(confidence=0.1, box_iou=0.75, absolute=1e-3)
)
```

Labels must match exactly, scores within `confidence`, boxes by overlap, text exactly, and numbers
within `absolute` or `relative`.

A detection model reports objects from a certain score on, so an object that scores 0.51 in one run
and 0.49 in the other seems to vanish. `min_score` is that threshold: a detection that only one run
reports counts when its score exceeds it by more than `confidence`. Models from
[`load_detector`](../tutorials/hugging-face.md#detect-objects) set it themselves.

### Compare only the labels

Real object detectors move boxes and change the scores of faint objects in almost every frame, even
when nothing important changed. If nearly all frames differ, an investigation has nothing to compare
them with. `labels_above` compares only *which* labels score higher than a limit:

```python
result = session.replay(classify_shapes_fixed, tolerance=Tolerance(labels_above=0.7))
```

Scores, boxes, and the number of objects with the same label are then ignored. A label counts as
changed when it is above the limit in one run only, and its best score differs by more than
`confidence`. In the dashboard, choose the limit under **What to compare** on the Replay page. On the
command line, use `--labels-above 0.7`.

What is left out is really left out: a second person who disappears from a picture goes unnoticed.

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
