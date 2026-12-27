import type { ErrorInfo } from "./generated/protocol.js";

/** Base class of every error this package throws. `code` is stable and safe to branch on. */
export class StreamLensError extends Error {
  readonly code: string;

  constructor(code: string, message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = new.target.name;
    this.code = code;
  }
}

/** The server cannot be reached, or the connection was lost and could not be restored. */
export class ConnectionError extends StreamLensError {
  constructor(message: string, options?: ErrorOptions) {
    super("connection_error", message, options);
  }
}

/** The peer sent something that does not follow the protocol. */
export class ProtocolError extends StreamLensError {
  constructor(message: string, options?: ErrorOptions) {
    super("protocol_error", message, options);
  }
}

/** The server reported an error, for example a failed prediction. */
export class ServerError extends StreamLensError {
  /** Python exception type, when the failure came from user code. */
  readonly exception: string | null;
  /** The input the server could not read, if the error is about one. */
  readonly seq: number | undefined;

  constructor(
    info: Pick<ErrorInfo, "code" | "message"> & { exception?: string | null },
    seq?: number,
  ) {
    super(info.code, info.message);
    this.exception = info.exception ?? null;
    this.seq = seq;
  }
}

/** The session has ended, so nothing can be sent. */
export class SessionClosedError extends StreamLensError {
  constructor(message = "The session has ended.") {
    super("session_closed", message);
  }
}
