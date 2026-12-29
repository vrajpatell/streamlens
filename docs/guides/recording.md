# Recording

```python
import streamlens as sl


def mean(frame):
    return {"mean": float(frame.mean())}


with sl.record("experiment-1", tags=["baseline"]) as recording:
    session = recording.run(mean, source="synthetic:frames=20")

session.annotate("Looks right", seq=3)
```

`source` can be a file path, an iterable, a recorded session's inputs, a `DatasetSource`, or
`"synthetic"`. In the dashboard, tick **Record this session** in the playground.

## What is stored

- each input and output, by content hash, so repeated frames take space once;
- status, timing per stage, labels, notes, and errors with traceback;
- the model's name, its Hub commit or source hash, preprocessing, runtime configuration, seed,
  package versions, and hardware;
- a SHA-256 checksum for every payload.

Code and model weights are **not** stored. A replay needs you to pass the function.

Sessions live in `~/.streamlens`, or wherever `STREAMLENS_HOME` or `store=` points: one SQLite
database plus a directory of payload files. Nothing leaves the machine.

## Privacy

Camera and microphone data is personal, and so are many video files. Recording images or audio that
a browser or another client sends stores predictions, text, and timings, but no raw media, unless
you state consent. This holds for every kind of stream, also `input="image"`:

```python
from streamlens.errors import ConsentRequiredError
```

- in the dashboard, tick **Store the raw images** (or audio);
- in the protocol and the TypeScript client, set `record: { name, consent: true }`.

Without consent the session is marked *Inputs not recorded* and cannot be replayed. Image and
audio *outputs* of such a session are withheld too, because they may show the same person.

Error messages and tracebacks are redacted for common credential patterns before they are stored.
That is a safety net, not a guarantee.

## Read a session

```python
session = sl.load_session("experiment-1")  # name, id, or start of an id

for frame in session.frames(start=0, end=3):
    print(frame.seq, frame.status, frame.output, frame.timing.processing_ms)

print(session.metrics.latency["inference"].p95)
print(session.store.verify(session.id).ok)  # checks every checksum
```

Frames load one at a time, so long sessions do not fill memory.

## Share a session

```python
bundle = session.export("experiment-1.slens")
copy = sl.import_bundle(bundle)
```

A `.slens` file is a ZIP archive with JSON metadata, payloads, and checksums. Importing treats it
as untrusted: paths, sizes, compression ratios, and checksums are verified, and it never contains
pickled objects or code. `session.export(path, include_inputs=False)` leaves out raw inputs.

## Clean up

```bash
streamlens sessions list
streamlens sessions prune --max-age-days 30 --max-mb 2000        # shows what would be deleted
streamlens sessions prune --max-age-days 30 --max-mb 2000 --yes
```
