# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The
[version policy](docs/migration.md#version-policy) explains what a version number promises.

## [Unreleased]

First release candidate, planned as `0.1.0a1`.

### Added

- Streaming engine for functions, coroutines, generators, classes, and Transformers pipelines, with
  bounded queues, drop policies, timeouts, cancellation, and ordered concurrency.
- Recording to a local SQLite store, `.slens` bundles, integrity checks, and retention.
- Replay at full or original speed, by range, or frame by frame, with first divergence, tolerances,
  and the verdicts `match`, `changed`, `regression`, and `inconclusive`.
- Comparison of only the labels above a score, for object detectors: `Tolerance(labels_above=...)`.
- Investigation of a change: what sets the changed frames apart, and experiments that test
  brightness, contrast, and loudness as a cause.
- `compare` and `benchmark` with warmup, repeated trials, and Markdown and JSON reports.
- FastAPI server with a versioned WebSocket protocol and reconnection.
- Dashboard: Playground, Sessions, Replay, Compare, Performance, Console.
- Playground sources: camera, microphone, generated data, text, recorded sessions, and video files,
  which the browser decodes. A second stream can run on the same inputs, side by side.
- Playground on slow connections: camera frames are skipped and made smaller instead of queued, so
  that results stay current, and a message says so.
- Microphone in the Playground: choice of the device, its loudness, and a warning if it is silent.
- TypeScript client `@streamlens/client`, with `ping()` to learn what the server has received.
- Integrations: Transformers, Hub, Datasets, Gradio, FastRTC, Trackio, ONNX Runtime.
- Object detection with ONNX Runtime and without PyTorch: `load_detector` and `draw_detections`.
- Read-only MCP server.
- Plugins for inputs, renderers, model adapters, metrics, trackers, comparators, stages, and
  storage backends.
- Command line with JSON output, stable exit codes, and project templates.

[Unreleased]: https://github.com/vrajpatell/streamlens/commits/main
