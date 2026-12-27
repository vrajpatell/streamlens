export { StreamLens, type ClientOptions, type ConnectOptions } from "./client.js";
export {
  Session,
  type EventMap,
  type InputOptions,
  type InputPreview,
  type Latency,
  type Media,
  type PartialPrediction,
  type PredictOptions,
  type Prediction,
  type SessionState,
} from "./session.js";
export {
  ConnectionError,
  ProtocolError,
  ServerError,
  SessionClosedError,
  StreamLensError,
} from "./errors.js";
export { decodeEvent, encodeFrame, splitFrame, toPcm16 } from "./protocol.js";
export type * from "./generated/protocol.js";
export { PROTOCOL_VERSION } from "./generated/protocol.js";
