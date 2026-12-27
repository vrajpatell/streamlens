# Roadmap

Plans, not promises. Priorities follow what users report. Discuss them in the
[issues](https://github.com/vrajpatell/streamlens/issues).

## 0.1: reproducible debugging on one machine

The scope of the first alpha is listed in the
[changelog](https://github.com/vrajpatell/streamlens/blob/main/CHANGELOG.md).

## 0.2: trust the numbers, trust the replay

- GPU awareness: synchronized stage timing, device memory, seeding PyTorch and CUDA
- Video-encoded recordings, to make long camera sessions several times smaller
- `pytest` plugin: `assert_replay_matches("baseline.slens", model)`
- Comparators for speech and text included in the package
- Replay of the original drop pattern, not only of the original timing
- FastRTC with Gradio 6, as soon as FastRTC supports it
- A user study of the first ten minutes, and fixes for what it finds

## 0.3: more than one person

- Session store on a server, with accounts and per-user limits
- Notes and links for sharing a finding
- Signed bundles

## 1.0: stable

- Python API, protocol, storage format, and plugin API frozen under semantic versioning
- At least two minor releases without breaking changes before it
- External security review of the server and the importer
- Documented results on real models from several contributors' machines

## Not planned

Training, a model registry, hosted storage run by the project, and a general interface builder.
Good tools for these exist, and StreamLens should work with them.
