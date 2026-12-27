# Contributor tasks

Fifteen prepared tasks. Each can be copied into an issue. Comment on the issue before you start, so
that two people do not do the same work. Set up your environment with the
[contributing guide](https://github.com/vrajpatell/streamlens/blob/main/CONTRIBUTING.md).

Effort is an estimate for someone who has not seen the code: **S** an evening, **M** a weekend,
**L** several weeks of spare time.

## First contributions

### 1. Jump to the first and last frame with Home and End

- **Why**: in a long replay there is no quick way to reach the ends from the keyboard.
- **Where**: `useKeys` in `frontend/src/pages/Replay.tsx`; key table in `docs/guides/dashboard.md`.
- **Done when**: <kbd>Home</kbd> and <kbd>End</kbd> select the first and last frame, and
  `frontend/e2e/flows.spec.ts` tests both.
- **Skills**: TypeScript. **Effort**: S

### 2. Save comparisons as CSV

- **Why**: people continue their analysis in spreadsheets and notebooks.
- **Where**: `ComparisonReport.save` in `src/streamlens/evaluation/compare.py`; the row builder
  `_model_rows` is in `report.py`.
- **Done when**: `report.save("x.csv")` writes one row per model with unrounded numbers, using the
  `csv` module. Other suffixes still give a helpful error. The CLI option `-o` accepts `.csv` too.
- **Skills**: Python. **Effort**: S

### 3. Filter sessions by age on the command line

- **Why**: `sessions list` cannot answer "what did I record today?".
- **Where**: `_sessions` parser and handler in `src/streamlens/cli/main.py`; `Store.list_records`.
- **Done when**: `streamlens sessions list --since 2h` accepts `30m`, `2h`, `7d` and an ISO date.
  A wrong value exits with status 2 and names the accepted forms.
- **Skills**: Python, a little SQL. **Effort**: S

### 4. Background noise for synthetic audio

- **Why**: silence detection cannot be tested on clean sine tones.
- **Where**: `SyntheticAudio` in `src/streamlens/inputs/synthetic.py`.
- **Done when**: `noise=0.02` adds noise that depends only on the seed and the position, so two runs
  are identical. `"synthetic:seconds=3,noise=0.02"` works. Existing output does not change with the
  default `noise=0`.
- **Skills**: Python, NumPy. **Effort**: S

### 5. Copy a traceback from the Console

- **Why**: selecting a long traceback by hand is tedious when reporting a bug.
- **Where**: `frontend/src/pages/Console.tsx`; reuse `Button` from `components/ui.tsx`.
- **Done when**: a button copies the text and says so for two seconds, also to screen readers. If
  the clipboard is not available the button is hidden.
- **Skills**: React, accessibility basics. **Effort**: S

### 6. Show the size of the session store in `doctor`

- **Why**: recordings grow unnoticed.
- **Where**: `diagnose` in `src/streamlens/cli/doctor.py`.
- **Done when**: the report includes the number of sessions, the total size, and the free disk
  space, in text and JSON. It suggests `sessions prune` below 1 GB of free space, and stays fast
  with 100,000 payload files (use the sizes in the database).
- **Skills**: Python. **Effort**: S

### 7. A project template for video files

- **Why**: `streamlens init` covers cameras but not the common case of an existing video.
- **Where**: `src/streamlens/cli/templates/`; the registry in `cli/main.py`.
- **Done when**: `streamlens init --template video` creates an app that records a run over a video
  given on the command line, and a small generated clip works without any file. The template is
  covered by the existing template test in `tests/integration/test_cli.py`.
- **Skills**: Python. **Effort**: S

### 8. More prompts for `SyntheticText`

- **Why**: three fixed prompts are too few to notice length-dependent latency.
- **Where**: `SyntheticText` in `src/streamlens/inputs/synthetic.py`.
- **Done when**: `SyntheticText(prompts=[...])` accepts your own list and `words=200` generates a
  prompt of that length from the seed. The defaults do not change.
- **Skills**: Python. **Effort**: S

### 9. Explain the verdict in the dashboard

- **Why**: new users do not know why a replay is *changed* and not *regression*.
- **Where**: `Verdict` in `frontend/src/pages/Replay.tsx`; wording in
  `docs/tutorials/regression-detective.md`.
- **Done when**: a disclosure below the verdict explains the three verdicts in two sentences each.
  It works with the keyboard, on a phone, and in both themes.
- **Skills**: React, writing. **Effort**: S

### 10. Example: compare two video codecs or qualities

- **Why**: people ask how much JPEG quality affects a model. StreamLens can answer that.
- **Where**: a new file in `examples/`, a row in `examples/README.md`, a test in
  `tests/integration/test_examples.py`.
- **Done when**: the example re-encodes synthetic frames at several JPEG qualities as a
  preprocessing stage, replays one recording through each, and prints accuracy and size. It runs
  offline in under 20 seconds.
- **Skills**: Python, Pillow. **Effort**: S to M

## Advanced

### 11. GPU-aware measurement

- **Why**: GPU work is asynchronous. Without synchronization, inference looks fast and the time
  appears in the next stage.
- **Where**: `src/streamlens/profiling/metrics.py`, stage timing in
  `src/streamlens/runtime/engine.py`.
- **Design questions**: how to detect that a processor uses CUDA or MPS without importing PyTorch;
  whether to synchronize always or only on request, as it lowers throughput; how to test without a
  GPU in CI.
- **Done when**: device memory and synchronized stage times appear in metrics, benchmark reports,
  and the Performance page, with an RFC describing the cost of measuring.
- **Skills**: PyTorch, CUDA. **Effort**: L

### 12. Video-encoded recordings

- **Why**: storing each frame as an image makes a ten-minute camera session gigabytes large.
- **Where**: `src/streamlens/recording/recorder.py`, `store.py`, `bundle.py`.
- **Design questions**: lossless or visually lossless; random access for stepping through a replay;
  crash recovery of the segment being written; what input digests mean for lossy storage.
- **Done when**: an RFC is accepted, recordings are opt-in smaller, replay verifies its inputs, old
  stores open unchanged, and a benchmark shows size and speed.
- **Skills**: PyAV, storage formats. **Effort**: L

### 13. A pytest plugin

- **Why**: a replay is a natural regression test, but users write the same setup each time.
- **Where**: a new `streamlens.testing` module with a `pytest11` entry point.
- **Design questions**: where baselines live, how to update them on purpose, how to treat timing on
  shared CI machines.
- **Done when**: `assert_replay_matches("baseline.slens", model, tolerance=...)` fails with the
  first divergence in the message and writes a report; `--streamlens-update` rewrites baselines.
  pytest stays an optional dependency.
- **Skills**: pytest internals. **Effort**: M

### 14. Reproduce the original drops in a replay

- **Why**: some bugs appear only when frames are missing, for example in trackers. `mode="original"`
  repeats the timing, but drops depend on the speed of the machine.
- **Where**: `src/streamlens/replay/engine.py`; drops are recorded per frame.
- **Design questions**: stateful processors must see exactly the frames they saw; how a comparison
  treats frames that both runs skipped.
- **Done when**: `session.replay(model, drops="recorded")` feeds only the frames that were processed,
  a stateful tracker gives identical results, and a property test covers random drop patterns.
- **Skills**: asyncio, property-based testing. **Effort**: M

### 15. Per-client limits for shared servers

- **Why**: one visitor can take all session slots of a public demo.
- **Where**: `src/streamlens/server/live.py`, `security.py`, `config.py`.
- **Design questions**: how to identify clients behind a proxy without trusting any
  `X-Forwarded-For`; limits for sessions, inputs per second, and compute time.
- **Done when**: limits are configurable, off on localhost, reported to the client as a typed error
  that the TypeScript client understands, covered by tests with concurrent clients, and described
  in the threat model.
- **Skills**: networking, security. **Effort**: M to L
