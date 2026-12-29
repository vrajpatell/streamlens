# Implementation status

State on 29 December 2026, before the first release (`0.1.0a1`). Nothing is published.
For the design see [docs/architecture.md](docs/architecture.md); for the reasons behind it see
[docs/decisions.md](docs/decisions.md).

## Phases

| Phase | State | Where |
|---|---|---|
| 0 Foundation: names, API, protocol, tooling | done | `docs/decisions.md`, `pyproject.toml` |
| 1 Engine and server | done | `runtime/`, `core/`, `server/` |
| 2 Recording, replay, regression detection and investigation | done | `recording/`, `replay/` |
| 3 Dashboard and TypeScript client | done | `frontend/`, `packages/typescript-client/` |
| 4 Hugging Face, Gradio, FastRTC, Trackio, ONNX | done | `integrations/`, `tracking/` |
| 5 Comparison, benchmarks, profiling | done | `evaluation/`, `profiling/`, `benchmarks/` |
| 6 MCP server and plugins | done | `mcp/`, `plugins/`, `examples/plugins/` |
| 7 Examples, documentation, CI | done | `examples/`, `docs/`, `.github/` |
| 8 Engineering review | done | see below |

## Checks on the final code

| Check | Result |
|---|---|
| pytest, Python 3.12 | 463 passed, 11 modules or tests skipped because of missing packages |
| pytest, Python 3.13 with Gradio 6 | 437 passed, 9 skipped because of missing packages |
| Integration suites with Transformers, Hub, Datasets, ONNX, Trackio, Gradio 5, FastRTC | 49 passed |
| ONNX and Hub suites with real packages, Python 3.13 | 14 passed |
| Vitest: dashboard / client | 25 / 36 passed |
| Playwright, Chromium, three viewports, light and dark | 56 passed |
| Ruff, mypy strict, ESLint, Prettier, `tsc`, generated types | clean |
| Documentation build, strict | clean |
| Wheel in clean environments: core only and `[ui]` | works |
| Docker image: build, health check, token, non-root user | works |
| Workflow files | pass `actionlint`; `ci.yml` runs on every pull request |

Branch coverage: runtime 90.7%, recording 93.2%, replay 90.0%, server 85.3%, CLI 83.3%. The overall
figure of 81% (lines and branches) counts `integrations/` as uncovered, because those tests run in
separate environments.

Checked by hand with real models from the Hub: MobileNetV2 on a photo, Whisper tiny on a speech
recording, SmolLM2-135M on a question, and the code of the Hugging Face tutorial.

YOLOS-tiny was run next to its 8-bit version on a 5-second WebM clip made from one photo, in the
Playground and then on the Replay page (60 frames, 320 pixels, 4 shared CPU cores):

- 40 of 60 outputs differ with the default tolerances, 11 of them in the labels.
- The 8-bit version was not reliably faster on this processor, only smaller.
- The investigation named no cause for these differences. Compared by labels above 0.7 only, 4 of the
  60 outputs differ.
- A deliberately broken preprocessing step was tried on a similar clip that gets darker halfway. With
  the default tolerances all 60 frames differed, so there was nothing to compare. With
  [`labels_above`](docs/guides/replay.md#compare-only-the-labels) at 0.6, 0.7, and 0.8 the
  investigation named dark images first. Its experiment supported that only partly, because
  brightening the dark frames restored 5 of 39, 11 of 38, and 28 of 40 of them.

## Not verified

- macOS and Windows beyond the automated tests in CI.
- The compatibility, release, and documentation deployment workflows. They have never run.
- GPUs. Device memory is reported when PyTorch provides it; no GPU was available.
- Physical cameras and microphones. The browser tests use Chromium's simulated devices.
- WebRTC across a real network, and TURN servers.
- Firefox and Safari, also for reading video files.
- MP4 files in the Playground. The test browser has no H.264 decoder; WebM was tested.
- Ownership of the `@streamlens` scope on npm.

## Defects found in the review

Each has a regression test.

- After a reconnect, a half-open old connection could take events meant for the new one.
- A client that sent `stop` and vanished could leave its session and recording open forever.
- Clients could loosen the `timeout`, `max_fps`, and `sample_every` set by the developer.
- Uploads were written to disk before the size limit and read-only mode were checked.
- CORS preflight requests failed when a token was set.
- The API documentation page loaded scripts from a public server. It was removed; the schema is
  still at `/api/openapi.json`.
- `executor="process"`: a hung worker was not stopped, and one crash broke all later inputs.
- A sink that failed to start left the recorder running.
- An input that waited while the session closed could stay `pending` in the recording.
- Several recordings that opened a brand-new store at the same moment sometimes failed with
  "database is locked", reported as a corrupt store (about 4% of attempts in a stress test, none in
  3,174 attempts after the fix).
- Accuracy counted dropped frames, so a slower candidate looked less accurate.
- Bundles exported during recording were imported as still recording.
- Recent Transformers versions no longer reveal the loaded commit, so it was missing from
  recordings. `load_pipeline` now resolves it first.
- Audio files that end without a pause never got a final transcript.
- Quantized ONNX models gave different results on x86 processors without VNNI, because 8-bit weights
  overflow there. Found by the first CI run; `quantize` now uses 7 of the 8 bits.
- Printing a report failed on terminals whose encoding lacks a character of a label, as is common on
  Windows.
- The Gradio comparison offered streams that do not fit the chosen session.

### Found by the audit of 27 December 2026

- A processor that changed a JSON input in place also changed the recorded input, and the inputs of
  the other models in `compare` and of later trials in `benchmark`.
- Comparing runs without a common frame gave the verdict `match`. It is now `inconclusive`, and the
  command line exits with code 3.
- A detection that lost or gained its box counted as unchanged.
- The largest numeric or confidence change ignored everything after the first difference.
- Ranges of divergent frames included dropped and failed frames between them.
- `predict()` in the TypeScript client waited forever for inputs that the server sampled out,
  received too late, could not read, or whose result it discarded for a slow connection. The server
  now reports the first three.
- A dashboard job cancelled before it started occupied its slot forever, and one long job stopped the
  removal of old ones.
- `compare(limit=n)` read one example more than `n`.
- The `ci-passed` check succeeded although matrix jobs had failed, whenever another job of the matrix
  never got a machine. It now checks every job of the run.

### Found while adding real models

- A camera sent to a stream declared as `input="image"` or `"video"` was recorded with its raw images
  although the person had not agreed. Consent is now needed for all live images and audio.

## Known limits

- FastRTC 0.0.34 requires Gradio 5, so `[webrtc]` and `[all]` install Gradio 5. Use `[gradio]`
  without them for Gradio 6.
- A plain `transformers.pipeline` does not reveal its commit; use `load_pipeline`, or pass
  `revision=`.
- A Python thread cannot be stopped. After a timeout the function runs on until it checks
  `ctx.cancelled`; use `executor="process"` for code that may hang.
- Replay repeats inputs and configuration. It cannot remove nondeterminism in models or hardware.
- Workflow actions are pinned to major versions, not to commit hashes.
- MkDocs Material is supported until May 2027. Its successor is Zensical.
- Objects that Python cannot copy, such as open files, are shared between the models of a comparison.
- Benchmarks come from one shared 4-core virtual machine and mostly use models with random weights.

## How to continue

1. Work through [the release checklist](docs/community/release-checklist.md).
2. Pick from [the roadmap](docs/community/roadmap.md) or the
   [contributor tasks](docs/community/contributor-tasks.md).

Set up a checkout as described in [CONTRIBUTING.md](CONTRIBUTING.md). To check the Hugging Face
tutorial against the real Hub, run
`STREAMLENS_TEST_HUB=1 pytest tests/integration/test_docs.py -k hugging` with the `huggingface`
extra installed.
