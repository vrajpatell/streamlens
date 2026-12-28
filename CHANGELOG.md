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
- Investigation of a change: what sets the changed frames apart, and experiments that test
  brightness, contrast, and loudness as a cause.
- `compare` and `benchmark` with warmup, repeated trials, and Markdown and JSON reports.
- FastAPI server with a versioned WebSocket protocol and reconnection.
- Dashboard: Playground, Sessions, Replay, Compare, Performance, Console.
- TypeScript client `@streamlens/client`.
- Integrations: Transformers, Hub, Datasets, Gradio, FastRTC, Trackio, ONNX Runtime.
- Read-only MCP server.
- Plugins for inputs, renderers, model adapters, metrics, trackers, comparators, stages, and
  storage backends.
- Command line with JSON output, stable exit codes, and project templates.

[Unreleased]: https://github.com/vrajpatell/streamlens/commits/main
