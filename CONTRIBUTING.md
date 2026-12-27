# Contributing

Thank you for considering it. Bug reports with a small recording, documentation fixes, and new
integrations are all useful. Look at the
[contributor tasks](docs/community/contributor-tasks.md) for prepared first tasks.

Everyone taking part agrees to the [code of conduct](CODE_OF_CONDUCT.md).

## Set up

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), and Node.js 22+.

```bash
git clone https://github.com/vrajpatell/streamlens.git
cd streamlens
npm ci && npm run build
uv sync --extra ui --extra video --extra mcp
uv run streamlens demo
```

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest -n auto
npm run lint && npm run typecheck && npm test
npx playwright install chromium && npm run e2e
```

Tests of optional packages live in `tests/compatibility` and are skipped when a package is
missing:

```bash
uv run --all-extras --with onnx pytest tests/compatibility
```

They create tiny random models locally and need no network. CI runs everything on Linux and the
Python tests on macOS and Windows too.

After changing `schemas/protocol.py` or HTTP models, run `uv run python scripts/generate_types.py`.

For the frontend, run `streamlens demo --no-browser` and `npm run dev`; Vite forwards requests to
the server.

## Expectations

- **Tests.** A fix comes with a test that fails without it. Prefer real behaviour over mocks.
- **Types.** Public functions are annotated and pass `mypy --strict`.
- **Dependencies.** The core depends on NumPy and Pydantic only. Anything else belongs to an extra
  and is imported inside the function that uses it.
- **Numbers.** Performance claims include the command, raw results, and hardware.
- **Privacy.** Nothing may send data without the user asking for it.
- **Text.** Error messages say what happened and what to do next.
- Add a line to `CHANGELOG.md` under *Unreleased* for changes users notice.

Larger changes to public interfaces, the protocol, or the storage format start with an
[RFC issue](https://github.com/vrajpatell/streamlens/issues/new/choose), so that nobody writes code
that cannot be merged.

Contributions are licensed under Apache-2.0, as described in section 5 of the license. There is no
contributor agreement to sign.
