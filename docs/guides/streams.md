# Streams

A stream is a function that receives one input at a time and returns a result.

```python
import streamlens as sl

app = sl.App("My application")


@app.stream(input="webcam", output="image")
def mirror(frame):
    return frame[:, ::-1]
```

`@sl.stream(...)` and `sl.launch()` do the same on a default application. Use `sl.App` when a
process holds several applications, in tests, and in libraries.

The decorator returns your function unchanged, so `mirror(array)` still works in a unit test.

## Inputs and outputs

| Input | Your function receives |
|---|---|
| `webcam`, `image`, `video` | RGB image, `uint8` array of shape `(height, width, 3)` |
| `microphone`, `audio` | `sl.AudioChunk` with `samples` (`float32`, -1 to 1) and `sample_rate` |
| `text` | `str` |
| `json` | Any JSON value |
| `tensor` | NumPy array |

| Output | Return |
|---|---|
| `image` | Array or PIL image |
| `predictions` | `[{"label": ..., "score": ..., "box": {...}}]`, `{label: score}`, or a label |
| `audio` | `sl.AudioChunk`, or samples at the input's rate |
| `text` | `str`, or yield pieces |
| `json` | JSON values, dataclasses, Pydantic models, arrays |
| `tensor` | NumPy array or PyTorch tensor |

Annotate the parameter to change what arrives: `frame: PIL.Image.Image` gives a PIL image,
`chunk: np.ndarray` on an audio stream gives bare samples. Return `None` for "no result".

`webcam` and `microphone` differ from `image` and `audio` in one way: recordings of them never
contain raw media without consent.

## Kinds of processors

Functions, `async` functions, generators, async generators, callable objects, and Transformers
pipelines all work. A generator streams partial results:

```python
@app.stream(input="text", output="text")
async def shout(prompt, ctx: sl.Context):
    for word in prompt.split():
        yield word.upper() + " "
```

A class keeps state. Every session gets its own instance:

```python
@app.stream(input="webcam", output="json")
class Motion:
    def setup(self):  # optional: load what the session needs
        self.previous = None

    def process(self, frame):
        gray = frame.mean(axis=2)
        change = 0.0 if self.previous is None else float(abs(gray - self.previous).mean())
        self.previous = gray
        return {"motion": change}
```

## Shared resources

`sl.Depends` provides values that should not be created per frame. With `scope="app"` all sessions
share one instance, which is what a large model needs:

```python
def load_labels():
    labels = ["cold", "warm"]
    yield labels  # code after yield runs at shutdown


@app.stream(input="json", output="json")
def describe(value, labels=sl.Depends(load_labels, scope="app")):
    return labels[int(value > 20)]
```

## Context

A parameter annotated with `sl.Context` receives information about the current item:

```python
@app.stream(input="json", output="json")
def work(value, ctx: sl.Context):
    with ctx.stage("lookup"):  # timed, shown next to the built-in stages
        result = value * 2
    if result > 100:
        ctx.annotate("Unusually large", result)  # stored with the recording
    return {"n": ctx.seq, "result": result}
```

`ctx.state` is a dictionary private to the session. Long loops should check `ctx.cancelled`.

## When inputs arrive faster than results

Every session has a bounded queue. The policy decides what happens when it is full:

| `backpressure` | Behaviour | Suits |
|---|---|---|
| `drop_oldest` (default for live streams) | Discards the oldest waiting input | Video: stay current |
| `drop_newest` | Discards the arriving input | Keep what was accepted first |
| `block` (default for recording, replay, benchmarks) | The producer waits | Text, files, evaluation |

For an expensive model on live video, `queue_size=1` with `drop_oldest` always processes the newest
frame. Dropped inputs are counted, shown, and recorded with a reason. Nothing disappears silently.

## Limits

Pass options per stream, or set them for all streams in the [configuration](configuration.md):

```python
@app.stream(input="webcam", output="json", timeout=2.0, max_fps=15, queue_size=4)
def careful(frame):
    return frame.shape
```

- `timeout`: an item that takes longer fails with status `timeout`. Python cannot stop a running
  thread, so the next item waits until the old call returns. With `executor="process"` the worker
  process is ended and replaced, which suits code that may hang.
- `concurrency`: process several items of one session at once. Results stay in order.
- `executor`: `"thread"` (default), `"inline"` for very fast functions, or `"process"` for pure
  Python code that needs a CPU core of its own. A process function must live in an importable
  module, not in the script you run.
- `sample_every`, `max_fps`: skip inputs on purpose; counted separately from drops.

## Preprocessing

Stages that belong to the model can be listed separately. They are timed on their own and stored
by name, and a replay can swap them:

```python
def grayscale(frame):
    return frame.mean(axis=2)


@app.stream(input="image", output="json", preprocess=[grayscale])
def average(image):
    return float(image.mean())
```

## Run without a server

```python
import asyncio


async def main():
    async with app.open_session("average") as session:
        for item in sl.SyntheticFrames(5).items():
            await session.submit(item.value)
        await session.drain()
        print(session.counters)


asyncio.run(main())
```
