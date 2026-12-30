import {
  ServerError,
  StreamLens,
  type ConnectOptions,
  type EndedEvent,
  type InputPreview,
  type MetricsSnapshot,
  type Prediction,
  type Session,
  type SessionState,
} from "@streamlens/client";
import { useSyncExternalStore } from "react";
import { base } from "./api";
import { decibels, samplesOf } from "./audio";
import { asError } from "./hooks";
import { isPredictions } from "./predictions";

export interface LivePoint {
  seq: number;
  ms: number;
  status: Prediction["status"];
  /** What the stream answered, to compare with another run; undefined for media and failures. */
  answer: string | undefined;
}

/**
 * The labels of a prediction as text. Detections count as a set; of a ranking, in which every
 * entry describes the same thing, only the first one matters.
 */
export function answerOf(payload: unknown): string | undefined {
  if (payload === null || payload === undefined) return undefined;
  if (!isPredictions(payload)) return JSON.stringify(payload);
  const boxes = new Set(payload.map((p) => JSON.stringify(p.box ?? null)));
  if (boxes.size === 1) return payload[0]?.label;
  return payload
    .map((p) => p.label)
    .sort()
    .join(", ");
}

/** On how many inputs two runs both answered, and on how many of those with the same labels. */
export function agreement(a: LivePoint[], b: LivePoint[]): { same: number; both: number } {
  const answers = new Map(a.map((p) => [p.seq, p.answer]));
  let same = 0;
  let both = 0;
  for (const { seq, answer } of b) {
    const other = answers.get(seq);
    if (answer === undefined || other === undefined) continue;
    both++;
    if (answer === other) same++;
  }
  return { same, both };
}

/** The newest input that every run has answered; undefined if there is none. */
export function newestShared(runs: { seq: number }[][]): number | undefined {
  const [first = [], ...others] = runs;
  const sets = others.map((run) => new Set(run.map((p) => p.seq)));
  return first.findLast((p) => sets.every((set) => set.has(p.seq)))?.seq;
}

export interface LiveEvent {
  id: number;
  at: number;
  kind: "prediction" | "dropped" | "error" | "state";
  text: string;
  seq?: number;
}

export interface Turn {
  seq: number;
  prompt: string;
  answer: string;
  status: Prediction["status"] | "running";
  firstMs?: number;
  totalMs?: number;
}

const MAX_POINTS = 600;
const MAX_EVENTS = 200;
const MAX_TURNS = 50;
/** Two runs of one source are up to a second or so apart. */
const MAX_RECENT = 60;
const MAX_LEVELS = 100;

export interface LiveSnapshot {
  state: SessionState | "idle";
  session: Session | undefined;
  prediction: Prediction | undefined;
  input: InputPreview | undefined;
  /** The latest results and inputs, to show two runs at the same input. */
  recent: Prediction[];
  inputs: InputPreview[];
  /** Loudness of the latest chunks of audio, in decibels. */
  levels: number[];
  metrics: (MetricsSnapshot & { undelivered: number }) | undefined;
  roundTripMs: number | undefined;
  points: LivePoint[];
  events: LiveEvent[];
  turns: Turn[];
  ended: EndedEvent | undefined;
  error: Error | undefined;
}

const idle = (): LiveSnapshot => ({
  state: "idle",
  session: undefined,
  prediction: undefined,
  input: undefined,
  recent: [],
  inputs: [],
  levels: [],
  metrics: undefined,
  roundTripMs: undefined,
  points: [],
  events: [],
  turns: [],
  ended: undefined,
  error: undefined,
});

const push = <T>(list: T[], item: T, limit: number): T[] =>
  list.length < limit ? [...list, item] : [...list.slice(list.length - limit + 1), item];

/**
 * One live run. Events may arrive hundreds of times per second, so they are collected in
 * bounded lists and the page renders at most once per animation frame.
 */
export class LiveRun {
  #snapshot = idle();
  #published = this.#snapshot;
  #listeners = new Set<() => void>();
  #frame = 0;
  #eventId = 0;

  subscribe = (listener: () => void): (() => void) => {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  };

  get = (): LiveSnapshot => this.#published;

  async start(options: ConnectOptions): Promise<Session | undefined> {
    await this.stop();
    this.#snapshot = { ...idle(), state: "connecting" };
    this.#changed();
    try {
      const session = await new StreamLens({ url: base() }).connect(options);
      this.#attach(session);
      return session;
    } catch (error) {
      this.#update({ state: "closed", error: asError(error) });
      return undefined;
    }
  }

  /** End the run and forget its results. */
  async reset(): Promise<void> {
    await this.stop();
    this.#snapshot = idle();
    this.#changed();
  }

  async stop(): Promise<void> {
    const { session } = this.#snapshot;
    if (session && session.state !== "closed") await session.close({ drain: false });
  }

  /** End the run after the inputs that were already sent. */
  async finish(): Promise<void> {
    await this.#snapshot.session?.close();
  }

  ask(prompt: string): void {
    const { session, turns } = this.#snapshot;
    if (!session) return;
    const seq = session.send(prompt);
    const turn: Turn = { seq, prompt, answer: "", status: "running" };
    this.#update({ turns: push(turns, turn, MAX_TURNS) });
  }

  /** Remember how loud a chunk of the input is. */
  hear(samples: Float32Array): void {
    this.#update({ levels: push(this.#snapshot.levels, decibels(samples), MAX_LEVELS) });
  }

  #attach(session: Session): void {
    this.#update({ session, state: session.state });
    session.on("state", (state) => {
      this.#log("state", `Connection ${state}`);
      this.#update({ state });
    });
    session.on("input", (input) => {
      if (input.media?.type.startsWith("audio/")) this.hear(samplesOf(input.media));
      this.#update({ input, inputs: push(this.#snapshot.inputs, input, MAX_RECENT) });
    });
    session.on("metrics", (metrics) => this.#update({ metrics }));
    session.on("latency", ({ roundTripMs }) => this.#update({ roundTripMs }));
    session.on("dropped", (event) => {
      // Sampling is a setting, not a problem, and could fill the log many times a second.
      if (event.reason !== "sampled_out") {
        this.#log("dropped", `Dropped: ${event.reason}`, event.seq);
      }
      this.#turn(event.seq, { status: "cancelled" });
    });
    session.on("error", (error) => {
      const seq = error instanceof ServerError ? error.seq : undefined;
      this.#log("error", error.message, seq);
      if (seq !== undefined) this.#turn(seq, { status: "error" });
    });
    session.on("partial", (event) => {
      const turn = this.#snapshot.turns.find((t) => t.seq === event.seq);
      if (!turn) return;
      const firstMs = turn.firstMs ?? event.elapsed_ms;
      this.#turn(event.seq, { answer: turn.answer + String(event.payload), firstMs });
    });
    session.on("prediction", (prediction) => {
      const { timing, seq, status, error } = prediction;
      const point = {
        seq,
        ms: timing.total_ms - timing.queue_ms,
        status,
        answer: status === "ok" ? answerOf(prediction.payload) : undefined,
      };
      this.#update({ points: push(this.#snapshot.points, point, MAX_POINTS) });
      if (status === "ok") {
        const recent = push(this.#snapshot.recent, prediction, MAX_RECENT);
        this.#update({ prediction, recent });
      } else this.#log("error", error?.message ?? status, seq);
      const answer = typeof prediction.payload === "string" ? prediction.payload : undefined;
      this.#turn(seq, {
        status,
        totalMs: timing.total_ms,
        ...(answer !== undefined && { answer }),
      });
    });
    session.on("closed", ({ ended, error }) => {
      if (error) this.#log("error", error.message);
      this.#update({ state: "closed", ended, error });
    });
  }

  #turn(seq: number, changes: Partial<Turn>): void {
    const { turns } = this.#snapshot;
    if (!turns.some((t) => t.seq === seq)) return;
    this.#update({ turns: turns.map((t) => (t.seq === seq ? { ...t, ...changes } : t)) });
  }

  #log(kind: LiveEvent["kind"], text: string, seq?: number): void {
    const event: LiveEvent = { id: this.#eventId++, at: Date.now(), kind, text };
    if (seq !== undefined) event.seq = seq;
    this.#update({ events: push(this.#snapshot.events, event, MAX_EVENTS) });
  }

  #update(changes: Partial<LiveSnapshot>): void {
    this.#snapshot = { ...this.#snapshot, ...changes };
    this.#changed();
  }

  #changed(): void {
    if (this.#frame) return;
    this.#frame = requestAnimationFrame(() => {
      this.#frame = 0;
      this.#published = this.#snapshot;
      for (const listener of this.#listeners) listener();
    });
  }
}

export const useLiveRun = (run: LiveRun): LiveSnapshot =>
  useSyncExternalStore(run.subscribe, run.get);
