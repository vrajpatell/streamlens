# Streaming protocol

Version **1.0**, over a WebSocket at `/ws`. The models in
[`schemas/protocol.py`](https://github.com/vrajpatell/streamlens/blob/main/src/streamlens/schemas/protocol.py)
are the source of truth; [`protocol.schema.json`](protocol.schema.json) and the TypeScript types
are generated from them.

## Framing

A text frame is one JSON message. A binary frame adds a media body:

| Offset | Size | Content |
|---|---|---|
| 0 | 3 | `SLN` |
| 3 | 1 | Framing version, `1` |
| 4 | 4 | Length *N* of the JSON message, big-endian |
| 8 | *N* | JSON message |
| 8+*N* | rest | Image file, 16-bit PCM audio, or `.npy` array |

## A session

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>S: start {stream, source?, options?, record?}
    S->>C: ready {token, session_id, config, next_seq}
    C->>S: input {seq: 0, client_ts} + body
    C->>S: input {seq: 1, client_ts} + body
    S->>C: output {seq: 0, client_ts, payload, timing}
    S->>C: dropped {seq: 1, reason: "queue_full_oldest"}
    S->>C: metrics {fps, latency, counters}
    S->>C: heartbeat
    C->>S: ping {id, client_ts}
    S->>C: pong {id, client_ts}
    C->>S: stop {drain: true}
    S->>C: ended {reason, counters, recorded_session_id}
```

## Client messages

| `type` | Purpose |
|---|---|
| `start` | Begin a session. `source` is `client` (default), `synthetic`, `session`, or `plugin` |
| `resume` | Continue after a lost connection with `session_id`, `token`, `last_event_id` |
| `input` | One input. Media goes into the body, text and JSON into `data` |
| `control` | `pause`, `resume`, or `cancel` the items in progress |
| `stop` | End the session; `drain: false` discards waiting inputs |
| `ping` | Measure the round trip and keep the connection alive. Send one for every `heartbeat` |

## Server events

Every event has `schema_version`, `session_id`, `stream_id`, `event_id`, and `server_ms`. Events
about an input repeat its `seq`, `trace_id`, and `client_ts`.

| `type` | Purpose |
|---|---|
| `ready` | The session runs. `next_seq` is the first input the server has not seen |
| `chunk` | Partial result number `index` |
| `output` | Final result with `status` `ok`, `error`, `timeout`, or `cancelled` |
| `dropped` | The input gets no result, with a `reason` such as `queue_full_oldest`, `sampled_out`, or `out_of_order` |
| `input` | Preview of an input produced on the server |
| `metrics` | Measurements so far; `undelivered` counts events skipped for a slow client |
| `error` | A problem outside the model. `seq` names the input if one could not be read. After `fatal: true` the server disconnects |
| `heartbeat`, `pong`, `ended` | Liveness and end of the session |

## Guarantees

- **Order.** Results arrive in input order, also with `concurrency` above one.
- **Accounting.** Every input leads to exactly one `output` or `dropped` event, or an `error` with
  its `seq`, unless a slow client makes the server skip it. A repeated `seq` is ignored.
- **Slow clients.** The server keeps at most `outbox_size` events per client. Video and
  prediction events are then replaced by newer ones and counted in `undelivered`. Text and audio
  are never skipped; the session waits.
- **Reconnection.** A session survives a lost connection for `reconnect_grace` seconds. After
  `resume`, missed events are repeated from a bounded history. Clients must ignore an `event_id`
  they have seen.
- **Liveness.** The server closes a connection with code 4408 after `idle_timeout` seconds without a
  message. A client that only waits, for example after `stop`, must answer each `heartbeat` with a
  `ping`.
- **Clocks.** `client_ts` is returned untouched. Server times are milliseconds since the session
  start on a monotonic clock. The two are never combined.

## Compatibility

Clients must ignore unknown fields in server events. The server rejects unknown fields in client
messages, so that typing errors surface. A new minor version only adds optional fields or event
types; a breaking change raises the major version, and a server refuses versions it does not
speak.

`GET /api/openapi.json` describes the HTTP endpoints the dashboard uses. They are internal and may
change in any release before 1.0.
