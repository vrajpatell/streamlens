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
import { asError } from "./hooks";

export interface LivePoint {
  seq: number;
  ms: number;
  status: Prediction["status"];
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

export interface LiveSnapshot {
  state: SessionState | "idle";
  session: Session | undefined;
  prediction: Prediction | undefined;
  input: InputPreview | undefined;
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

  async stop(): Promise<void> {
    const { session } = this.#snapshot;
    if (session && session.state !== "closed") await session.close({ drain: false });
  }

  ask(prompt: string): void {
    const { session, turns } = this.#snapshot;
    if (!session) return;
    const seq = session.send(prompt);
    const turn: Turn = { seq, prompt, answer: "", status: "running" };
    this.#update({ turns: push(turns, turn, MAX_TURNS) });
  }

  #attach(session: Session): void {
    this.#update({ session, state: session.state });
    session.on("state", (state) => {
      this.#log("state", `Connection ${state}`);
      this.#update({ state });
    });
    session.on("input", (input) => this.#update({ input }));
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
      const point = { seq, ms: timing.total_ms - timing.queue_ms, status };
      this.#update({ points: push(this.#snapshot.points, point, MAX_POINTS) });
      if (status === "ok") this.#update({ prediction });
      else this.#log("error", error?.message ?? status, seq);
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
