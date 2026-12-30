import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ConnectionError,
  ProtocolError,
  ServerError,
  SessionClosedError,
  StreamLens,
  decodeEvent,
  encodeFrame,
  splitFrame,
  toPcm16,
  type ConnectOptions,
  type ErrorEvent,
  type Session,
} from "../src/index.js";
import { FakeSocket, chunk, ended, failure, output, ready } from "./fake.js";

const client = (options = {}): StreamLens =>
  new StreamLens({
    url: "http://host:1/base/",
    WebSocket: FakeSocket as unknown as typeof WebSocket,
    ...options,
  });

async function connected(options = {}, connect: ConnectOptions = {}): Promise<Session> {
  const opening = client(options).connect({ stream: "echo", ...connect });
  FakeSocket.last.open();
  FakeSocket.last.event({ ...ready() });
  return opening;
}

beforeEach(() => {
  FakeSocket.instances = [];
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("connecting", () => {
  it("builds the socket address and introduces itself", async () => {
    const opening = client({ token: "a b" }).connect({
      stream: "echo",
      record: { name: "run", consent: true },
    });
    expect(FakeSocket.last.url).toBe("ws://host:1/base/ws?token=a%20b");
    FakeSocket.last.open();
    expect(FakeSocket.last.sent).toEqual([
      {
        type: "start",
        schema_version: "1.0",
        stream: "echo",
        record: { name: "run", consent: true },
      },
    ]);
    FakeSocket.last.event({ ...ready() });
    const session = await opening;
    expect([session.id, session.state]).toEqual(["s1", "open"]);
  });

  it("rejects bad URLs", () => {
    expect(() => client({ url: "nope" })).toThrow("Not a valid URL");
    expect(() => client({ url: "ftp://x" })).toThrow("http://");
  });

  it("reports server refusals with their code", async () => {
    const opening = client().connect({ stream: "none" });
    FakeSocket.last.open();
    FakeSocket.last.event({ ...failure("configuration_error", true) });
    await expect(opening).rejects.toMatchObject({ code: "configuration_error" });
  });

  it("fails when the server is unreachable or silent", async () => {
    const unreachable = client().connect({ stream: "echo" });
    FakeSocket.last.drop();
    await expect(unreachable).rejects.toBeInstanceOf(ConnectionError);
    const silent = client({ connectTimeoutMs: 10 }).connect({ stream: "echo" });
    vi.advanceTimersByTime(11);
    await expect(silent).rejects.toThrow("in time");
  });

  it("stops when aborted, before and after opening", async () => {
    await expect(
      client().connect({ stream: "echo", signal: AbortSignal.abort() }),
    ).rejects.toMatchObject({ name: "AbortError" });
    const controller = new AbortController();
    const opening = client().connect({ stream: "echo", signal: controller.signal });
    controller.abort();
    await expect(opening).rejects.toMatchObject({ name: "AbortError" });

    const second = new AbortController();
    const session = await connected({}, { signal: second.signal });
    second.abort();
    expect(session.state).toBe("closed");
    expect(FakeSocket.last.sent.at(-1)).toEqual({ type: "stop", drain: false });
  });
});

describe("inputs", () => {
  it("numbers inputs and keeps images in order", async () => {
    const session = await connected();
    expect(session.send("a")).toBe(0);
    const slow = new Blob(["1"], { type: "image/png" });
    slow.arrayBuffer = () =>
      new Promise((resolve) => setTimeout(() => resolve(new Uint8Array([1]).buffer), 50));
    const images = Promise.all([session.sendImage(slow), session.sendImage(new Blob(["2"]))]);
    await vi.advanceTimersByTimeAsync(60);
    expect(await images).toEqual([1, 2]);
    expect(FakeSocket.last.sent.filter((m) => m.type === "input")[1]).toMatchObject({
      media_type: "image/png",
    });
    session.sendAudio(new Float32Array([0, 1, -2]), 16000);
    expect(FakeSocket.last.sent.at(-1)).toMatchObject({
      seq: 3,
      sample_rate: 16000,
      body: new Uint8Array([0, 0, 255, 127, 1, 128]),
    });
  });

  it("confirms with a ping that everything before it arrived", async () => {
    const session = await connected();
    const latency = vi.fn();
    session.on("latency", latency);
    const first = session.ping();
    const second = session.ping();
    const [a, b] = FakeSocket.last.sent.slice(-2) as unknown as { id: number; client_ts: number }[];
    vi.advanceTimersByTime(30);
    FakeSocket.last.event({ ...ready(-1), type: "pong", id: a?.id, client_ts: a?.client_ts });
    await expect(first).resolves.toBe(30);
    expect(latency).toHaveBeenCalledWith({ roundTripMs: 30 });
    expect(b?.id).not.toBe(a?.id);
    FakeSocket.last.drop();
    await expect(second).rejects.toBeInstanceOf(ConnectionError);
    await expect(session.ping()).rejects.toBeInstanceOf(ConnectionError);
  });

  it("holds inputs back while the socket is congested, dropping the oldest", async () => {
    const session = await connected({ maxPendingInputs: 2, maxBufferedBytes: 10 });
    const dropped: number[] = [];
    session.on("dropped", (e) => dropped.push(e.seq));
    FakeSocket.last.bufferedAmount = 100;
    for (let i = 0; i < 4; i++) session.send(i);
    expect(session.pendingInputs).toBe(2);
    expect(dropped).toEqual([0, 1]);
    FakeSocket.last.bufferedAmount = 0;
    vi.advanceTimersByTime(25);
    expect(FakeSocket.last.inputs()).toEqual([2, 3]);
  });

  it("matches predictions to requests and forwards partial results", async () => {
    const session = await connected();
    const parts: unknown[] = [];
    const prediction = session.predict("hi", { onPartial: (p) => parts.push(p.payload) });
    FakeSocket.last.event({ ...chunk(1, 0, 0, "he") });
    FakeSocket.last.event({ ...chunk(2, 9, 0, "other") });
    FakeSocket.last.event({ ...output(3, 0, { payload: "hello" }) });
    expect((await prediction).payload).toBe("hello");
    expect(parts).toEqual(["he"]);
  });

  it("rejects predictions that fail, are dropped, aborted, or orphaned", async () => {
    const session = await connected();
    const failed = session.predict(1);
    const error = {
      code: "processor_error",
      message: "no",
      exception: "ValueError",
      traceback: null,
    };
    FakeSocket.last.event({ ...output(1, 0, { status: "error", error }) });
    await expect(failed).rejects.toMatchObject({
      code: "processor_error",
      exception: "ValueError",
    });

    const dropped = session.predict(2);
    FakeSocket.last.event({
      ...output(2, 1),
      type: "dropped",
      reason: "queue_full",
    });
    await expect(dropped).rejects.toMatchObject({ code: "dropped" });

    const controller = new AbortController();
    const aborted = session.predict(3, { signal: controller.signal });
    controller.abort();
    await expect(aborted).rejects.toMatchObject({ name: "AbortError" });
    expect(FakeSocket.last.sent.at(-1)).toEqual({ type: "control", action: "cancel" });

    const unreadable = session.predict("?");
    FakeSocket.last.event({ ...failure("payload_error", false, 0) });
    FakeSocket.last.event({ ...failure("payload_error", false, 3) });
    await expect(unreadable).rejects.toMatchObject({ code: "payload_error", seq: 3 });

    const skipped = session.predict("a");
    const next = session.predict("b");
    FakeSocket.last.event({ ...output(4, 5) }); // the result of input 4 was discarded
    await expect(skipped).rejects.toMatchObject({ code: "undelivered" });
    expect((await next).seq).toBe(5);

    const orphan = session.predict(4);
    FakeSocket.last.event({ ...ended(5) });
    await expect(orphan).rejects.toBeInstanceOf(SessionClosedError);
    expect(() => session.send(5)).toThrow(SessionClosedError);
  });
});

it("understands errors of servers that do not name the input", async () => {
  const session = await connected();
  const errors: unknown[] = [];
  session.on("error", (error) => errors.push(error));
  const { seq, ...older } = failure("payload_error", false) as ErrorEvent;
  expect(seq).toBeNull();
  FakeSocket.last.event(older);
  expect(errors).toEqual([expect.objectContaining({ code: "payload_error", seq: undefined })]);
});

describe("reconnecting", () => {
  it("resumes, repeats lost inputs, and ignores repeated events", async () => {
    const session = await connected();
    const states: string[] = [];
    const seen: number[] = [];
    session.on("state", (s) => states.push(s));
    session.on("prediction", (e) => seen.push(e.seq));
    for (let i = 0; i < 3; i++) session.send(i);
    FakeSocket.last.event({ ...output(1, 0) });
    FakeSocket.last.drop();
    session.send(3);
    await vi.advanceTimersByTimeAsync(300);
    expect(FakeSocket.instances).toHaveLength(2);
    FakeSocket.last.open();
    expect(FakeSocket.last.sent[0]).toEqual({
      type: "resume",
      schema_version: "1.0",
      session_id: "s1",
      token: "t",
      last_event_id: 1,
    });
    FakeSocket.last.event({ ...ready(-1, { resumed: true, next_seq: 2 }) });
    expect(FakeSocket.last.inputs()).toEqual([2, 3]);
    FakeSocket.last.event({ ...output(1, 0) });
    FakeSocket.last.event({ ...output(2, 1) });
    expect(seen).toEqual([0, 1]);
    expect(states).toEqual(["reconnecting", "open"]);
  });

  it("detects a silent connection", async () => {
    await connected();
    await vi.advanceTimersByTimeAsync(21_000);
    expect(FakeSocket.instances.length).toBeGreaterThan(1);
  });

  it("gives up after the configured number of attempts", async () => {
    const session = await connected({ maxReconnectAttempts: 2, reconnectDelayMs: 1 });
    const closed = vi.fn();
    session.on("closed", closed);
    for (let i = 0; i < 3; i++) {
      FakeSocket.last.drop();
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(closed).toHaveBeenCalledOnce();
    expect(session.state).toBe("closed");
    await vi.advanceTimersByTimeAsync(60_000);
    expect(FakeSocket.instances).toHaveLength(3);
  });

  it("does not fight a connection that replaced it", async () => {
    const session = await connected();
    FakeSocket.last.drop(4409, "replaced");
    expect(session.state).toBe("closed");
  });
});

describe("events", () => {
  it("measures round trips and reports metrics problems and errors", async () => {
    const session = await connected();
    const latency = vi.fn();
    const errors: string[] = [];
    session.on("latency", latency);
    session.on("error", (e) => errors.push(e.code));
    FakeSocket.last.event({ ...ready(-1), type: "heartbeat" });
    const ping = FakeSocket.last.sent.at(-1) as unknown as { id: number; client_ts: number };
    vi.advanceTimersByTime(7);
    FakeSocket.last.event({ ...ready(-1), type: "pong", id: ping.id, client_ts: ping.client_ts });
    expect(latency).toHaveBeenCalledWith({ roundTripMs: 7 });
    FakeSocket.last.event({ ...failure("payload_error", false) });
    FakeSocket.last.event({ type: "surprise" });
    expect(errors).toEqual(["payload_error", "protocol_error"]);
    expect(session.state).toBe("open");
  });

  it("closes gracefully once", async () => {
    const session = await connected();
    const unsubscribed = vi.fn();
    session.on("closed", unsubscribed)();
    const closing = Promise.all([session.close(), session.close({ drain: false })]);
    expect(FakeSocket.last.sent.filter((m) => m.type === "stop")).toEqual([
      { type: "stop", drain: true },
    ]);
    FakeSocket.last.event({ ...ended(1) });
    await closing;
    expect(unsubscribed).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe("wire format", () => {
  it("round-trips binary frames", () => {
    const frame = encodeFrame({ type: "input", seq: 1 }, new Uint8Array([9, 8]));
    const [header, body] = splitFrame((frame as Uint8Array<ArrayBuffer>).buffer);
    expect(JSON.parse(header)).toEqual({ type: "input", seq: 1 });
    expect([...body]).toEqual([9, 8]);
    expect(() => splitFrame(new ArrayBuffer(4))).toThrow(ProtocolError);
    const cut = (frame as Uint8Array<ArrayBuffer>).slice(0, 12).buffer;
    expect(() => splitFrame(cut)).toThrow("truncated");
  });

  it.each([
    ["{", "malformed"],
    ['"text"', "Unknown event"],
    [JSON.stringify({ ...ready(), token: 5 }), "ready.token"],
    [JSON.stringify({ ...ready(), schema_version: "2.0" }), "schema_version"],
    [JSON.stringify({ ...output(0, 1), timing: null }), "output.timing"],
    [JSON.stringify({ ...output(0, 1.5) }), "integer"],
    [JSON.stringify({ ...output(0, 1), status: "odd" }), "output.status"],
    [JSON.stringify({ ...output(0, 1), client_ts: undefined }), "client_ts: missing"],
  ])("rejects %s", (text, reason) => {
    expect(() => decodeEvent(text)).toThrow(reason);
  });

  it("tolerates additions from newer servers", () => {
    expect(decodeEvent(JSON.stringify({ ...ready(), added_later: 1 })).event.type).toBe("ready");
  });

  it("clips audio instead of wrapping around", () => {
    expect([...new Int16Array(toPcm16(new Float32Array([2, -2])).buffer)]).toEqual([32767, -32767]);
  });

  it("keeps server error details", () => {
    expect(new ServerError({ code: "x", message: "m" })).toMatchObject({
      name: "ServerError",
      code: "x",
      exception: null,
    });
  });
});
