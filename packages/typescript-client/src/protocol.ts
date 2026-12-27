import { ProtocolError } from "./errors.js";
import { SERVER_SCHEMA, type ClientMessage, type ServerEvent } from "./generated/protocol.js";

interface Schema {
  $ref?: string;
  const?: unknown;
  enum?: unknown[];
  anyOf?: Schema[];
  type?: string;
  items?: Schema;
  properties?: Record<string, Schema>;
  required?: string[];
  additionalProperties?: Schema | boolean;
}

const definitions = SERVER_SCHEMA.$defs as unknown as Record<string, Schema>;
const events = SERVER_SCHEMA.events as Record<string, string>;

/**
 * Check `value` against the generated schema and return the first problem.
 *
 * Unknown properties are accepted so that newer 1.x servers can add fields.
 */
function problem(schema: Schema, value: unknown, path: string): string | undefined {
  if (schema.$ref !== undefined) {
    const target = definitions[schema.$ref.slice("#/$defs/".length)];
    return target ? problem(target, value, path) : `${path}: unknown type`;
  }
  if ("const" in schema) return value === schema.const ? undefined : `${path}: unexpected value`;
  if (schema.enum) return schema.enum.includes(value) ? undefined : `${path}: unexpected value`;
  if (schema.anyOf) {
    const problems = schema.anyOf.map((option) => problem(option, value, path));
    return problems.includes(undefined) ? undefined : problems[0];
  }
  switch (schema.type) {
    case undefined:
      return undefined;
    case "null":
      return value === null ? undefined : `${path}: expected null`;
    case "integer":
      return Number.isInteger(value) ? undefined : `${path}: expected an integer`;
    case "array": {
      if (!Array.isArray(value)) return `${path}: expected an array`;
      if (!schema.items) return undefined;
      for (const [index, item] of value.entries()) {
        const found = problem(schema.items, item, `${path}[${index}]`);
        if (found) return found;
      }
      return undefined;
    }
    case "object": {
      if (typeof value !== "object" || value === null || Array.isArray(value)) {
        return `${path}: expected an object`;
      }
      const record = value as Record<string, unknown>;
      for (const key of schema.required ?? []) {
        if (!(key in record)) return `${path}.${key}: missing`;
      }
      for (const [key, item] of Object.entries(record)) {
        const known = schema.properties?.[key];
        const extra = schema.additionalProperties;
        const inner = known ?? (typeof extra === "object" ? extra : undefined);
        const found = inner && problem(inner, item, `${path}.${key}`);
        if (found) return found;
      }
      return undefined;
    }
    default:
      return typeof value === schema.type ? undefined : `${path}: expected a ${schema.type}`;
  }
}

const MAGIC = [0x53, 0x4c, 0x4e, 0x01]; // "SLN", framing version 1

/** Serialize a message. The result is binary only when there is a body. */
export function encodeFrame(
  message: ClientMessage,
  body?: Uint8Array,
): string | Uint8Array<ArrayBuffer> {
  if (!body) return JSON.stringify(message);
  const header = new TextEncoder().encode(JSON.stringify(message));
  const frame = new Uint8Array(8 + header.length + body.length);
  frame.set(MAGIC);
  new DataView(frame.buffer).setUint32(4, header.length);
  frame.set(header, 8);
  frame.set(body, 8 + header.length);
  return frame;
}

/** Split a binary frame into its JSON header and body. The body is a view, not a copy. */
export function splitFrame(data: ArrayBuffer): [string, Uint8Array<ArrayBuffer>] {
  const bytes = new Uint8Array(data);
  if (bytes.length < 8 || MAGIC.some((byte, index) => bytes[index] !== byte)) {
    throw new ProtocolError("Binary frame does not start with a supported StreamLens marker.");
  }
  const end = 8 + new DataView(data).getUint32(4);
  if (end > bytes.length) throw new ProtocolError("Binary frame header is truncated.");
  return [new TextDecoder().decode(bytes.subarray(8, end)), bytes.subarray(end)];
}

/** Decode and validate one server message. */
export function decodeEvent(data: string | ArrayBuffer): {
  event: ServerEvent;
  body: Uint8Array<ArrayBuffer> | undefined;
} {
  const [header, body] = typeof data === "string" ? [data, undefined] : splitFrame(data);
  let value: unknown;
  try {
    value = JSON.parse(header);
  } catch (cause) {
    throw new ProtocolError("The server sent malformed JSON.", { cause });
  }
  const type = (value as { type?: unknown } | null)?.type;
  const reference = typeof type === "string" ? events[type] : undefined;
  if (reference === undefined) throw new ProtocolError(`Unknown event type: ${String(type)}.`);
  const found = problem({ $ref: reference }, value, String(type));
  if (found) throw new ProtocolError(`Invalid event: ${found}.`);
  return { event: value as ServerEvent, body };
}

/** Convert samples in [-1, 1] to little-endian signed 16-bit PCM. */
export function toPcm16(samples: Float32Array): Uint8Array {
  const view = new DataView(new ArrayBuffer(samples.length * 2));
  samples.forEach((sample, index) => {
    const clipped = Math.max(-1, Math.min(1, sample));
    view.setInt16(index * 2, Math.round(clipped * 32767), true);
  });
  return new Uint8Array(view.buffer);
}
