import type { ConnectOptions, StreamLens } from "./client.js";
import { ConnectionError, ProtocolError, ServerError, SessionClosedError } from "./errors.js";
import {
  PROTOCOL_VERSION,
  type ChunkEvent,
  type ClientMessage,
  type DroppedEvent,
  type EndedEvent,
  type InputEvent,
  type InputMessage,
  type MetricsEvent,
  type OutputEvent,
  type ReadyEvent,
  type ServerEvent,
} from "./generated/protocol.js";
import { decodeEvent, encodeFrame, toPcm16 } from "./protocol.js";

/**
 * - `connecting`: waiting for the first `ready`
 * - `open`: events flow
 * - `reconnecting`: the connection was lost; the session continues on the server meanwhile
 * - `closed`: finished, for whatever reason
 */
export type SessionState = "connecting" | "open" | "reconnecting" | "closed";

/** Encoded image, PCM audio, or NumPy array that came with an event. */
export interface Media {
  type: string;
  data: Uint8Array<ArrayBuffer>;
}

export type Prediction = OutputEvent & { media: Media | undefined };
export type PartialPrediction = ChunkEvent & { media: Media | undefined };
export type InputPreview = InputEvent & { media: Media | undefined };

export interface Latency {
  /** Time from sending a ping to receiving its answer, on this machine's clock. */
  roundTripMs: number;
}

export interface EventMap {
  /** A result, successful or not; check `status`. */
  prediction: Prediction;
  /** A piece of a streaming result, such as a token. */
  partial: PartialPrediction;
  /** An input produced by a server-side source. */
  input: InputPreview;
  /** An input that will get no prediction. */
  dropped: Pick<DroppedEvent, "seq" | "reason">;
  metrics: MetricsEvent["metrics"] & { undelivered: number };
  latency: Latency;
  state: SessionState;
  /** A problem that does not end the session, e.g. an undecodable input. */
  error: ServerError | ProtocolError;
  /** Emitted once. `error` is set when the session did not end normally. */
  closed: { ended: EndedEvent | undefined; error: Error | undefined };
}

export interface InputOptions {
  /** Defaults to the next number. Must increase. */
  seq?: number;
  /** Capture time on this machine; echoed back with the result. Defaults to now. */
  timestamp?: number;
}

export interface PredictOptions extends InputOptions {
  onPartial?: (partial: PartialPrediction) => void;
  /** Aborting cancels the running computation on the server. */
  signal?: AbortSignal;
}

interface Outgoing {
  seq: number;
  data: string | Uint8Array<ArrayBuffer>;
}

type Handler<K extends keyof EventMap> = (event: EventMap[K]) => void;

const ignore = (): void => undefined;
const now = (): number => performance.now();

/** One streaming session. Created by {@link StreamLens.connect}. */
export class Session {
  /** Details of the session, as reported by the server. */
  ready!: ReadyEvent;

  readonly #client: StreamLens;
  readonly #request: ConnectOptions & { stream: string };
  readonly #handlers = new Map<keyof EventMap, Set<Handler<never>>>();
  readonly #opened = Promise.withResolvers<undefined>();
  readonly #finished = Promise.withResolvers<undefined>();
  #state: SessionState = "connecting";
  #socket: WebSocket | undefined;
  #lastEventId = -1;
  #lastMessageAt = now();
  #nextSeq = 0;
  /** Inputs not yet handed to the socket. */
  #pending: Outgoing[] = [];
  /** Recently sent inputs, repeated if a lost connection swallowed them. */
  #sent: Outgoing[] = [];
  /** Reading blobs is asynchronous; this chain keeps images in order. */
  #images: Promise<void> = Promise.resolve();
  #attempts = 0;
  #pingId = 0;
  #pings = new Map<number, PromiseWithResolvers<number>>();
  #stopping: ClientMessage | undefined;
  #timers = new Set<ReturnType<typeof setTimeout>>();
  #ticker: ReturnType<typeof setInterval> | undefined;
  #onAbort = (): void => this.#finish(undefined, abortReason(this.#request.signal));

  private constructor(client: StreamLens, request: ConnectOptions & { stream: string }) {
    this.#client = client;
    this.#request = request;
    this.#opened.promise.catch(ignore); // surfaced by open(); never unhandled
  }

  /** @internal */
  static async open(
    client: StreamLens,
    request: ConnectOptions & { stream: string },
  ): Promise<Session> {
    request.signal?.throwIfAborted();
    const session = new Session(client, request);
    request.signal?.addEventListener("abort", session.#onAbort);
    session.#after(client.options.connectTimeoutMs, () => {
      if (session.#state === "connecting") {
        session.#finish(undefined, new ConnectionError("The server did not answer in time."));
      }
    });
    session.#dial();
    await session.#opened.promise;
    return session;
  }

  get id(): string {
    return this.ready.session_id;
  }

  get state(): SessionState {
    return this.#state;
  }

  /** Inputs waiting for the connection. Skip capturing while this grows. */
  get pendingInputs(): number {
    return this.#pending.length;
  }

  /** Subscribe to an event. Returns a function that removes the handler. */
  on<K extends keyof EventMap>(type: K, handler: Handler<K>): () => void {
    let handlers = this.#handlers.get(type);
    if (!handlers) this.#handlers.set(type, (handlers = new Set()));
    handlers.add(handler);
    return () => handlers.delete(handler);
  }

  /** Send text or JSON-compatible data. Returns the sequence number of the input. */
  send(data: unknown, options: InputOptions = {}): number {
    return this.#input({ data }, undefined, options);
  }

  /** Send an encoded image, e.g. from `canvas.toBlob(..., "image/jpeg")`. */
  sendImage(image: Blob, options: InputOptions = {}): Promise<number> {
    const timestamp = options.timestamp ?? now();
    const send = async (): Promise<number> => {
      const body = new Uint8Array(await image.arrayBuffer());
      const header = { media_type: image.type || "image/jpeg" };
      return this.#input(header, body, { ...options, timestamp });
    };
    const sent = this.#images.then(send);
    this.#images = sent.then(ignore, ignore);
    return sent;
  }

  /** Send interleaved samples in [-1, 1]. */
  sendAudio(
    samples: Float32Array,
    sampleRate: number,
    options: InputOptions & { channels?: number } = {},
  ): number {
    const header = { sample_rate: sampleRate, channels: options.channels ?? 1 };
    return this.#input(header, toPcm16(samples), options);
  }

  /**
   * Send data and wait for its result. Rejects when the prediction fails, and when the server
   * drops, samples out, or cannot read the input.
   */
  predict(data: unknown, options: PredictOptions = {}): Promise<Prediction> {
    const { onPartial, signal } = options;
    signal?.throwIfAborted();
    const { promise, resolve, reject } = Promise.withResolvers<Prediction>();
    let seq = -1;
    const abort = (): void => {
      if (this.#state !== "closed") this.cancel();
      reject(abortReason(signal));
    };
    const subscriptions = [
      this.on("prediction", (event) => {
        if (event.seq > seq) {
          // Results arrive in input order, so the server discarded ours for a slow connection.
          const message = "The result was not delivered because the connection is too slow.";
          reject(new ServerError({ code: "undelivered", message }));
        }
        if (event.seq !== seq) return;
        if (event.status === "ok") resolve(event);
        else {
          const fallback = { code: event.status, message: `The prediction was ${event.status}.` };
          reject(new ServerError(event.error ?? fallback));
        }
      }),
      this.on("partial", (event) => {
        if (event.seq === seq) onPartial?.(event);
      }),
      this.on("dropped", (event) => {
        if (event.seq !== seq) return;
        reject(
          new ServerError({ code: "dropped", message: `Input was dropped: ${event.reason}.` }),
        );
      }),
      this.on("error", (error) => {
        if (error instanceof ServerError && error.seq === seq) reject(error);
      }),
      this.on("closed", ({ error }) => reject(error ?? new SessionClosedError())),
    ];
    signal?.addEventListener("abort", abort);
    try {
      seq = this.send(data, options);
    } catch (error) {
      reject(error);
    }
    return promise.finally(() => {
      signal?.removeEventListener("abort", abort);
      for (const unsubscribe of subscriptions) unsubscribe();
    });
  }

  /** Cancel the prediction that is running now. Queued inputs continue. */
  cancel(): void {
    this.#control("cancel");
  }

  /** Stop taking inputs from the queue or the server-side source until {@link resume}. */
  pause(): void {
    this.#control("pause");
  }

  resume(): void {
    this.#control("resume");
  }

  /**
   * Milliseconds until the server answers. Messages arrive in order, so the answer also confirms
   * every input sent before. While {@link pendingInputs} is 0, that makes it possible to send only
   * as much as the connection carries, whatever the model does. Rejects if the connection is lost.
   */
  ping(): Promise<number> {
    const id = this.#pingId;
    const answer = Promise.withResolvers<number>();
    if (this.#ping()) this.#pings.set(id, answer);
    else answer.reject(new ConnectionError("There is no connection."));
    return answer.promise;
  }

  /**
   * End the session and wait for the server's confirmation.
   *
   * With `drain` (the default) queued inputs are finished first.
   */
  async close({ drain = true }: { drain?: boolean } = {}): Promise<void> {
    if (this.#state !== "closed" && !this.#stopping) {
      this.#stopping = { type: "stop", drain };
      this.#flush();
    }
    await this.#finished.promise;
  }

  // -- sending ---------------------------------------------------------------------------

  #control(action: "pause" | "resume" | "cancel"): void {
    if (this.#state === "closed") throw new SessionClosedError();
    this.#transmit(encodeFrame({ type: "control", action }));
  }

  #input(
    fields: Omit<InputMessage, "type" | "seq">,
    body: Uint8Array | undefined,
    at: InputOptions,
  ) {
    if (this.#state === "closed" || this.#stopping) throw new SessionClosedError();
    const seq = at.seq ?? this.#nextSeq;
    this.#nextSeq = Math.max(this.#nextSeq, seq + 1);
    const message: ClientMessage = {
      type: "input",
      seq,
      client_ts: at.timestamp ?? now(),
      ...fields,
    };
    this.#pending.push({ seq, data: encodeFrame(message, body) });
    if (this.#pending.length > this.#client.options.maxPendingInputs) {
      const dropped = this.#pending.shift();
      if (dropped) this.#emit("dropped", { seq: dropped.seq, reason: "client_buffer_full" });
    }
    this.#flush();
    return seq;
  }

  #transmit(data: string | Uint8Array<ArrayBuffer>): boolean {
    if (this.#state !== "open" || this.#socket?.readyState !== 1) return false;
    this.#socket.send(data);
    return true;
  }

  #flush(): void {
    const { maxBufferedBytes, maxPendingInputs } = this.#client.options;
    let next: Outgoing | undefined;
    while ((next = this.#pending[0])) {
      if ((this.#socket?.bufferedAmount ?? 0) > maxBufferedBytes) {
        this.#after(20, () => this.#flush());
        return;
      }
      if (!this.#transmit(next.data)) return;
      this.#pending.shift();
      this.#sent.push(next);
      if (this.#sent.length > maxPendingInputs) this.#sent.shift();
    }
    if (this.#stopping) this.#transmit(encodeFrame(this.#stopping));
  }

  // -- connection ------------------------------------------------------------------------

  #dial(): void {
    const { url, token, WebSocket: Socket } = this.#client.options;
    const query = token ? `?token=${encodeURIComponent(token)}` : "";
    const socket = new Socket(`${url.replace(/^http/, "ws")}/ws${query}`);
    socket.binaryType = "arraybuffer";
    this.#socket = socket;
    socket.onopen = () => {
      this.#lastMessageAt = now();
      socket.send(encodeFrame(this.#hello()));
    };
    socket.onmessage = (message: MessageEvent<string | ArrayBuffer>) => {
      if (this.#socket !== socket) return;
      this.#lastMessageAt = now();
      try {
        const { event, body } = decodeEvent(message.data);
        this.#receive(event, body);
      } catch (error) {
        if (!(error instanceof ProtocolError)) throw error;
        this.#emit("error", error);
      }
    };
    socket.onclose = (event: CloseEvent) => {
      if (this.#socket === socket) this.#lost(event);
    };
  }

  #hello(): ClientMessage {
    if (this.#state === "reconnecting") {
      return {
        type: "resume",
        schema_version: PROTOCOL_VERSION,
        session_id: this.ready.session_id,
        token: this.ready.token,
        last_event_id: this.#lastEventId,
      };
    }
    const { stream, source, options, record } = this.#request;
    return {
      type: "start",
      schema_version: PROTOCOL_VERSION,
      stream,
      ...(source && { source }),
      ...(options && { options }),
      ...(record && { record }),
    };
  }

  #lost(event: CloseEvent): void {
    if (this.#state === "closed") return;
    clearInterval(this.#ticker);
    this.#failPings();
    const reason = event.reason ? `: ${event.reason}` : "";
    if (this.#state === "connecting") {
      // A session that never started has nothing to resume, so the caller decides what to do.
      this.#finish(undefined, new ConnectionError(`Cannot open a session${reason}.`));
      return;
    }
    if (event.code >= 4400 && event.code < 4500) {
      this.#finish(undefined, new ConnectionError(`The server closed the session${reason}.`));
      return;
    }
    const { maxReconnectAttempts, reconnectDelayMs, maxReconnectDelayMs } = this.#client.options;
    if (this.#attempts >= maxReconnectAttempts) {
      this.#finish(undefined, new ConnectionError("The connection was lost."));
      return;
    }
    this.#setState("reconnecting");
    const delay = Math.min(maxReconnectDelayMs, reconnectDelayMs * 2 ** this.#attempts++);
    // Jitter keeps many clients from returning at the same moment.
    this.#after(delay * (0.5 + Math.random() / 2), () => this.#dial());
  }

  #receive(event: ServerEvent, body: Uint8Array<ArrayBuffer> | undefined): void {
    if (event.event_id >= 0) {
      if (event.event_id <= this.#lastEventId) return; // repeated after a reconnection
      this.#lastEventId = event.event_id;
    }
    switch (event.type) {
      case "ready":
        this.#open(event);
        break;
      case "output":
        this.#emit("prediction", { ...event, media: media(event.media_type, body) });
        break;
      case "chunk":
        this.#emit("partial", { ...event, media: media(event.media_type, body) });
        break;
      case "input":
        this.#emit("input", { ...event, media: media(event.media_type, body) });
        break;
      case "dropped":
        this.#emit("dropped", event);
        break;
      case "metrics":
        this.#emit("metrics", { ...event.metrics, undelivered: event.undelivered });
        break;
      case "pong":
        this.#pings.get(event.id)?.resolve(now() - event.client_ts);
        this.#pings.delete(event.id);
        this.#emit("latency", { roundTripMs: now() - event.client_ts });
        break;
      case "error": {
        const error = new ServerError(event.error, event.seq ?? undefined);
        if (event.fatal) this.#finish(undefined, error);
        else this.#emit("error", error);
        break;
      }
      case "ended":
        this.#finish(event, undefined);
        break;
      case "heartbeat":
        // Answering messages, unlike a timer, is not throttled in background tabs.
        this.#ping();
        break;
    }
  }

  #ping(): boolean {
    return this.#transmit(encodeFrame({ type: "ping", id: this.#pingId++, client_ts: now() }));
  }

  #failPings(): void {
    for (const { reject } of this.#pings.values()) {
      reject(new ConnectionError("The connection was lost."));
    }
    this.#pings.clear();
  }

  #open(event: ReadyEvent): void {
    this.ready = event;
    this.#attempts = 0;
    if (event.resumed) {
      const lost = this.#sent.filter((input) => input.seq >= event.next_seq);
      this.#sent = this.#sent.filter((input) => input.seq < event.next_seq);
      this.#pending = [...lost, ...this.#pending];
    } else {
      this.#nextSeq = event.next_seq;
    }
    const period = event.heartbeat_interval * 1000;
    clearInterval(this.#ticker);
    this.#ticker = setInterval(() => {
      if (now() - this.#lastMessageAt > period * 3) this.#abandonSocket();
    }, period);
    this.#setState("open");
    this.#opened.resolve(undefined);
    this.#ping();
    this.#flush();
  }

  /** The peer went silent. Closing could take minutes, so reconnect without waiting for it. */
  #abandonSocket(): void {
    const socket = this.#socket;
    this.#socket = undefined;
    socket?.close();
    this.#lost({ code: 1006, reason: "" } as CloseEvent);
  }

  #finish(ended: EndedEvent | undefined, error: Error | undefined): void {
    if (this.#state === "closed") return;
    this.#setState("closed");
    clearInterval(this.#ticker);
    this.#failPings();
    for (const timer of this.#timers) clearTimeout(timer);
    this.#timers.clear();
    this.#pending = [];
    this.#sent = [];
    this.#request.signal?.removeEventListener("abort", this.#onAbort);
    if (this.#socket?.readyState === 1 && !ended) {
      // Free the server's resources now instead of after its reconnection grace period.
      this.#socket.send(encodeFrame({ type: "stop", drain: false }));
    }
    this.#socket?.close();
    this.#emit("closed", { ended, error });
    this.#opened.reject(error ?? new SessionClosedError());
    this.#finished.resolve(undefined);
  }

  // -- helpers ---------------------------------------------------------------------------

  #setState(state: SessionState): void {
    if (this.#state === state) return;
    this.#state = state;
    this.#emit("state", state);
  }

  #after(ms: number, action: () => void): void {
    const timer = setTimeout(() => {
      this.#timers.delete(timer);
      action();
    }, ms);
    this.#timers.add(timer);
  }

  #emit<K extends keyof EventMap>(type: K, event: EventMap[K]): void {
    for (const handler of [...(this.#handlers.get(type) ?? [])]) {
      try {
        (handler as unknown as Handler<K>)(event);
      } catch (error) {
        // One faulty handler must not break the session or the other handlers.
        queueMicrotask(() => {
          throw error;
        });
      }
    }
  }
}

function media(type: string | null, data: Uint8Array<ArrayBuffer> | undefined): Media | undefined {
  return type !== null && data ? { type, data } : undefined;
}

function abortReason(signal: AbortSignal | undefined): Error {
  const reason: unknown = signal?.reason;
  return reason instanceof Error ? reason : new DOMException("Aborted", "AbortError");
}
