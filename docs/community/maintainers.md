# Maintainer guide

## Triage

- Answer new issues within a week, if only to say when you will look.
- Labels: `bug`, `feature`, `rfc`, `docs`, `good first issue`, `help wanted`, `security`,
  `needs reproduction`, plus one area: `runtime`, `recording`, `server`, `dashboard`, `client`,
  `integrations`, `cli`.
- Close an issue that lacks a reproduction after a reminder and 30 days, with an invitation to
  reopen it.
- Move anything that sounds like a vulnerability to a private advisory at once.

## Review

A pull request can be merged when CI passes, one maintainer approved it, and new behaviour is
tested and documented. In addition:

- **Public interface, protocol, storage format**: needs an accepted RFC and an entry in
  [design decisions](../decisions.md). Storage changes need a migration and a test that opens an
  old store.
- **New dependency**: extras only. Check its license, maintenance, and import time.
- **Security-relevant code** (`server/security.py`, `recording/bundle.py`,
  `integrations/transformers.py`, `mcp/`): two reviewers once the project has them.
- **Workflows**: read every changed line. Never run code of a fork with secrets.

Never skip a failing test to merge. If a test is unreliable, fix it or its cause.

## Compatibility with other projects

`tests/compatibility` runs every week against the newest releases of Transformers, Datasets,
Gradio, FastRTC, Trackio, ONNX Runtime, and MCP. When it fails, fix the integration or set an upper
bound with a comment that explains the reason and links the issue.

## RFCs

Open for at least one week. The maintainers look for agreement and decide if there is none. Record
the result, including rejected alternatives, in [design decisions](../decisions.md).

## Becoming a maintainer

People who have contributed well over some months, in code, review, documentation, or support, are
invited by the current maintainers.
