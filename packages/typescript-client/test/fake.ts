import type { ClientMessage, ServerEvent } from "../src/index.js";

/** Scriptable stand-in for a browser WebSocket. */
export class FakeSocket {
  static instances: FakeSocket[] = [];
  static get last(): FakeSocket {
    const socket = FakeSocket.instances.at(-1);
    if (!socket) throw new Error("no socket was opened");
    return socket;
  }

  readyState = 0;
  bufferedAmount = 0;
  binaryType = "blob";
  sent: (ClientMessage & Record<string, unknown>)[] = [];
  onopen?: () => void;
  onmessage?: (event: { data: string | ArrayBuffer }) => void;
  onclose?: (event: { code: number; reason: string }) => void;

  constructor(readonly url: string) {
    FakeSocket.instances.push(this);
  }

  send(data: string | Uint8Array): void {
    if (typeof data === "string") {
      this.sent.push(JSON.parse(data) as never);
      return;
    }
    const size = new DataView(data.buffer, data.byteOffset).getUint32(4);
    const header = new TextDecoder().decode(data.subarray(8, 8 + size));
    const message = JSON.parse(header) as Record<string, unknown>;
    this.sent.push({ ...message, body: data.slice(8 + size) } as never);
  }

  close(): void {
    this.readyState = 3;
  }

  // -- controlled by tests --

  open(): void {
    this.readyState = 1;
    this.onopen?.();
  }

  event(event: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(event) });
  }

  drop(code = 1006, reason = ""): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }

  inputs(): number[] {
    return this.sent.filter((m) => m.type === "input").map((m) => m.seq);
  }
}

const base = (event_id: number) => ({
  schema_version: "1.0" as const,
  session_id: "s1",
  stream_id: "echo",
  event_id,
  server_ms: 1,
});

export const ready = (id = 0, extra: Record<string, unknown> = {}): ServerEvent => ({
  ...base(id),
  type: "ready",
  token: "t",
  resumed: false,
  stream: {
    name: "echo",
    input: "json",
    output: "json",
    description: "",
    rendered: false,
    model: {},
  },
  config: {},
  recording: false,
  recording_inputs: false,
  heartbeat_interval: 5,
  next_seq: 0,
  ...extra,
});

export const output = (
  id: number,
  seq: number,
  extra: Record<string, unknown> = {},
): ServerEvent => ({
  ...base(id),
  type: "output",
  seq,
  trace_id: `t${seq}`,
  client_ts: null,
  status: "ok",
  payload_type: "json",
  media_type: null,
  payload: seq,
  chunks: 0,
  timing: {
    queue_ms: 0,
    preprocess_ms: 0,
    inference_ms: 1,
    postprocess_ms: 0,
    total_ms: 1,
    first_output_ms: null,
    stages: {},
  },
  started_ms: 0,
  finished_ms: 1,
  error: null,
  ...extra,
});

export const chunk = (id: number, seq: number, index: number, payload: string): ServerEvent => ({
  ...base(id),
  type: "chunk",
  seq,
  trace_id: "t",
  client_ts: null,
  index,
  elapsed_ms: 1,
  payload_type: "text",
  media_type: null,
  payload,
});

export const failure = (code: string, fatal: boolean, seq: number | null = null): ServerEvent => ({
  ...base(-1),
  type: "error",
  error: { code, message: code, exception: null, traceback: null },
  seq,
  fatal,
});

export const ended = (id: number): ServerEvent => ({
  ...base(id),
  type: "ended",
  reason: "client_stopped",
  counters: {
    received: 0,
    accepted: 0,
    completed: 0,
    errors: 0,
    timeouts: 0,
    dropped: 0,
    cancelled: 0,
    sampled_out: 0,
    duplicates: 0,
    out_of_order: 0,
    gaps: 0,
  },
  recorded_session_id: null,
});
