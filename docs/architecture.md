# Architecture

```mermaid
flowchart LR
    subgraph Inputs
        B[Browser camera, microphone, text]
        F[Files, datasets, generators]
        R[(Recorded session)]
    end
    subgraph Runtime
        Q[Bounded queue] --> P[Preprocess] --> M[Your function] --> O[Postprocess]
    end
    subgraph Sinks
        W[WebSocket client]
        D[Recorder]
        X[Metrics]
        T[Tracker]
    end
    B -->|WebSocket or WebRTC| Q
    F --> Q
    R -->|replay| Q
    O --> W & D & X & T
    D --> R
```

Live streaming, recording, replay, comparison, and benchmarks run through the same engine. A
replayed frame therefore takes the code path of a live one.

## Modules

| Module | Responsibility |
|---|---|
| `schemas` | Pydantic models of records and protocol |
| `core` | `App`, stream definitions, types, processor adapters |
| `runtime` | Queue, engine, cancellation, timeouts, executors |
| `inputs`, `outputs` | Sources; codecs and renderers |
| `profiling` | Metrics, benchmark |
| `recording` | Store, recorder, sessions, bundles |
| `replay`, `evaluation` | Replay, divergence, comparison, reports |
| `server` | HTTP, WebSocket, security, dashboard files |
| `integrations`, `mcp`, `tracking`, `cli` | Edges; optional packages |

`schemas` depends on no other module. The server, the integrations, the MCP server, and the command
line sit at the edge: other modules load them only inside the function that needs them, such as
`App.launch`.

`import streamlens` loads only the standard library, NumPy, and Pydantic. Optional packages are
imported when a feature needs them. A test enforces this.

## One item through the engine

```mermaid
sequenceDiagram
    participant S as Source or client
    participant Q as Queue
    participant E as Engine
    participant K as Sinks
    S->>Q: submit(value)
    alt queue is full
        Q-->>K: on_drop(reason)
    end
    Q->>E: next item
    E->>E: preprocess, process, postprocess (timed)
    E->>K: on_chunk (generators)
    E->>K: on_result (input order)
```

- `StreamSession` owns one queue, one processor instance, and its tasks.
- Sinks receive results in input order and are awaited. A slow recorder slows processing instead
  of filling memory.
- Synchronous functions run in a worker thread. After a timeout the thread cannot be stopped, so
  the next item waits for it; two calls of one session never overlap by accident.
- Durations use `time.perf_counter_ns`. Wall-clock time is stored once per session, for display.

## Live sessions

`LiveHub` connects WebSockets to stream sessions. Each client has a bounded outbox; when it is
full, replaceable events make room for newer ones. A session outlives its socket for a grace
period and keeps recent events for replay after a reconnect. The
[protocol reference](reference/protocol.md) has the details.

## Storage

```text
~/.streamlens/
  streamlens.db      sessions, frames, annotations, benchmarks (SQLite, WAL)
  blobs/ab/abcdef…   payloads named by their SHA-256
```

Payload files are written before the rows that refer to them, so a crash can leave an unused file
but never a missing one. A recording that was not closed is marked *interrupted* and stays
readable. Unused files are removed later by garbage collection. The schema carries a version and
is migrated forward when a newer release opens it.

## Frontend

A React application built by Vite into `streamlens/server/static` and shipped in the wheel. It uses
`@streamlens/client` like any other client. The TypeScript types and runtime validators are
generated from the Python models by `scripts/generate_types.py`; CI fails when they are out of
date.

Decisions and their reasons are recorded in [Design decisions](decisions.md).
