import { ConnectionError, ServerError, StreamLensError } from "./errors.js";
import type { SourceSpec, StreamInfo } from "./generated/protocol.js";
import { Session } from "./session.js";

export interface ClientOptions {
  /** Address of the StreamLens server, e.g. `http://localhost:7860`. */
  url: string;
  /** Access token, when the server requires one. */
  token?: string;
  /** Give up after this many failed reconnection attempts in a row. Default 8. */
  maxReconnectAttempts?: number;
  /** First reconnection delay; it doubles up to `maxReconnectDelayMs`. Default 250. */
  reconnectDelayMs?: number;
  /** Default 10000. */
  maxReconnectDelayMs?: number;
  /** Time allowed for the server to accept a new session, including model loading. Default 60000. */
  connectTimeoutMs?: number;
  /**
   * Inputs kept while the connection is down or slower than the producer. When full, the oldest
   * is discarded and reported as a `dropped` event. Default 32.
   */
  maxPendingInputs?: number;
  /** Bytes the browser may buffer before inputs wait in the pending queue. Default 4 MiB. */
  maxBufferedBytes?: number;
  /** WebSocket implementation, for environments without a global one. */
  WebSocket?: typeof WebSocket;
}

export interface ConnectOptions {
  /** Stream name. Optional when the server offers exactly one. */
  stream?: string;
  /** Where inputs come from. Defaults to this client. */
  source?: Partial<SourceSpec>;
  /** Runtime overrides, e.g. `{ queue_size: 2, backpressure: "block" }`. */
  options?: Record<string, unknown>;
  /**
   * Record the session on the server. Raw camera or microphone data is stored only with
   * `consent: true`; ask the person being recorded first.
   */
  record?: { name: string; consent?: boolean };
  /** Aborting closes the session, also while it is still connecting. */
  signal?: AbortSignal;
}

/** Entry point: talks to one StreamLens server. */
export class StreamLens {
  readonly options: Required<Omit<ClientOptions, "token">> & { token: string | undefined };

  constructor(options: ClientOptions) {
    let url: URL;
    try {
      url = new URL(options.url);
    } catch (cause) {
      throw new StreamLensError("invalid_url", `Not a valid URL: ${options.url}`, { cause });
    }
    if (!/^https?:$/.test(url.protocol)) {
      throw new StreamLensError("invalid_url", "The URL must start with http:// or https://.");
    }
    const Socket = options.WebSocket ?? globalThis.WebSocket;
    this.options = {
      url: url.origin + url.pathname.replace(/\/+$/, ""),
      token: options.token,
      maxReconnectAttempts: options.maxReconnectAttempts ?? 8,
      reconnectDelayMs: options.reconnectDelayMs ?? 250,
      maxReconnectDelayMs: options.maxReconnectDelayMs ?? 10_000,
      connectTimeoutMs: options.connectTimeoutMs ?? 60_000,
      maxPendingInputs: options.maxPendingInputs ?? 32,
      maxBufferedBytes: options.maxBufferedBytes ?? 4 * 1024 * 1024,
      WebSocket: Socket,
    };
  }

  /** The streams this server offers. */
  async streams(signal?: AbortSignal): Promise<StreamInfo[]> {
    const { url, token } = this.options;
    let response: Response;
    try {
      response = await fetch(`${url}/api/info`, {
        signal: signal ?? null,
        headers: token ? { authorization: `Bearer ${token}` } : {},
      });
    } catch (cause) {
      signal?.throwIfAborted();
      throw new ConnectionError(`Cannot reach StreamLens at ${url}.`, { cause });
    }
    const body = (await response.json().catch(() => undefined)) as
      { streams?: StreamInfo[]; error?: { code: string; message: string } } | undefined;
    if (!response.ok || !body?.streams) {
      throw new ServerError(
        body?.error ?? { code: "http_error", message: `The server answered ${response.status}.` },
      );
    }
    return body.streams;
  }

  /** Start a session and wait until the server is ready for inputs. */
  async connect(options: ConnectOptions = {}): Promise<Session> {
    let { stream } = options;
    if (stream === undefined) {
      const names = (await this.streams(options.signal)).map((s) => s.name);
      if (names.length !== 1) {
        throw new StreamLensError(
          "stream_required",
          `Choose a stream: ${names.join(", ") || "the server has none"}.`,
        );
      }
      stream = names[0];
    }
    return Session.open(this, { ...options, stream: stream ?? "" });
  }
}
