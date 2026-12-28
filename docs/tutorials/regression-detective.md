# Find the frame where a model update goes wrong

A new model version passes your tests and looks fine on your desk. In production it fails some of
the time. This tutorial turns "some of the time" into a frame number.

## Record the version you trust

Recording stores every input, output, timing, and the configuration that produced them.

```python
import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed, regression_scene

with sl.record("shapes-v1") as recording:
    session = recording.run(classify_shapes, source=regression_scene(), output="predictions")

print(len(session), "frames,", session.metrics.counters.errors, "errors")
```

`source` accepts a video path, an iterable, a [dataset](hugging-face.md#evaluate-on-a-dataset), or
generated frames as here.

## Replay it through the candidate

```python
result = session.replay(classify_shapes_fixed)
result.show()

report = result.report
assert report.verdict == "regression"
assert report.first_divergence.seq == 120
```

The replay feeds the stored inputs, in order, to the new function. Digests of every input prove
that both versions saw the same data.

Four verdicts are possible:

| Verdict | Meaning |
|---|---|
| `match` | No output changed beyond the tolerances, and speed is similar |
| `changed` | Outputs differ, but nothing shows that they became worse |
| `regression` | New errors, more dropped frames, clearly slower, or less accurate on labelled data |
| `inconclusive` | No frame has an outcome in both runs, so nothing was compared |

StreamLens says *regression* here because the generated scene is labelled. Without labels a
different answer may be a better one, so the verdict would be *changed*.

## Look at the frames around it

```python
with session.step(classify_shapes_fixed) as stepper:
    stepper.seek(119)
    before = stepper.next()
    after = stepper.next()

print(before.output[0]["label"], "->", after.output[0]["label"])
```

Or open the **Replay** page (`streamlens serve`) to see both outputs drawn on the frame.

![Replay debugger at the first divergence](../images/replay-dark.png)

## Find out why

```python
why = result.investigate()
why.show()

cause = why.suspicions[0]
assert cause.factor == "brightness"
assert cause.experiment.outcome == "supported"
```

The first part of the answer is measured, and the second part is tested:

```text
1. The candidate treats dark images differently
   Measured: Brightness is below 27.58 in 180 of 180 changed frames, and in 0 of 120 unchanged ones. ...
   Test: supported. With pixel values times 1.86, 40 of 40 changed frames agree with the baseline
   again. With the opposite adjustment, 40 of 40 unchanged frames stop agreeing.
   Next: Look for a fixed threshold or normalization constant in the candidate.
```

`classify_shapes_fixed` does contain a fixed threshold. For how this works and when not to trust
it, see [investigating a change](../guides/replay.md#investigate-a-change).

## Keep it from coming back

`why.save("why.md")` writes a report that ends with a pytest test for one frame of each kind of
change. In CI, record both runs and compare them. The command exits with status 3 on a regression:

```bash
streamlens replay shapes-v1 --app new_version.py -o report.md
```

Commit the recording as a fixture with `streamlens export shapes-v1`. See
[recording](../guides/recording.md#share-a-session).

## Tune what counts as a change

```python
from streamlens import Tolerance

relaxed = session.replay(classify_shapes_fixed, tolerance=Tolerance(confidence=0.1, box_iou=0.8))
```

For outputs with their own notion of similarity, pass `comparator=`; see
[replay](../guides/replay.md#custom-comparison).
