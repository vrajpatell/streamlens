import type {
  Annotation,
  BenchmarkResult,
  CompareRequest,
  FrameRecord,
  Investigation,
  Job,
  LiveOverview,
  LogEntry,
  RegressionReport,
  ReplayRequest,
  ServerInfo,
  SessionPage,
  SessionRecord,
  Timeline,
} from "../generated/api";

export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Directory the dashboard is served from; differs when mounted inside another app. */
export const base = (): string => new URL(".", document.baseURI).href.replace(/\/$/, "");

type Query = Record<string, string | number | boolean | null | undefined>;

export function url(path: string, query: Query = {}): string {
  const values = Object.entries(query).filter(([, v]) => v !== undefined && v !== null && v !== "");
  const search = new URLSearchParams(values.map(([k, v]) => [k, String(v)]));
  return `${base()}/api${path}${values.length > 0 ? `?${search.toString()}` : ""}`;
}

async function request<T>(
  method: string,
  path: string,
  options: { query?: Query; json?: unknown; form?: FormData; signal?: AbortSignal } = {},
): Promise<T> {
  const init: RequestInit = { method };
  if (options.signal) init.signal = options.signal;
  if (options.form) init.body = options.form;
  if (options.json !== undefined) {
    init.body = JSON.stringify(options.json);
    init.headers = { "content-type": "application/json" };
  }
  let response: Response;
  try {
    response = await fetch(url(path, options.query), init);
  } catch (error) {
    if (options.signal?.aborted) throw error;
    throw new ApiError("offline", "The StreamLens server is not reachable.", 0);
  }
  if (response.status === 204) return undefined as T;
  const body = (await response.json().catch(() => undefined)) as unknown;
  if (!response.ok) {
    const error = (body as { error?: { code: string; message: string } } | undefined)?.error;
    throw new ApiError(
      error?.code ?? "http_error",
      error?.message ?? `The server answered with status ${response.status}.`,
      response.status,
    );
  }
  return body as T;
}

const id = encodeURIComponent;

/** Two recorded sessions, and how to compare them. */
export interface Comparison {
  baseline: string;
  candidate: string;
  /** Compare only labels with a score above this; everything if undefined. */
  labels_above?: number | undefined;
}

export const api = {
  info: (signal?: AbortSignal) => request<ServerInfo>("GET", "/info", { signal }),
  live: (signal?: AbortSignal) => request<LiveOverview>("GET", "/live", { signal }),
  logs: (query: Query, signal?: AbortSignal) =>
    request<LogEntry[]>("GET", "/logs", { query, signal }),
  benchmarks: (signal?: AbortSignal) =>
    request<BenchmarkResult[]>("GET", "/benchmarks", { signal }),
  sessions: (query: Query, signal?: AbortSignal) =>
    request<SessionPage>("GET", "/sessions", { query, signal }),
  session: (session: string, signal?: AbortSignal) =>
    request<SessionRecord>("GET", `/sessions/${id(session)}`, { signal }),
  timeline: (session: string, signal?: AbortSignal) =>
    request<Timeline>("GET", `/sessions/${id(session)}/timeline`, { signal }),
  frame: async (session: string, seq: number, signal?: AbortSignal) => {
    const query = { start: seq, end: seq + 1, limit: 1 };
    const path = `/sessions/${id(session)}/frames`;
    const frames = await request<FrameRecord[]>("GET", path, { query, signal });
    return frames[0] ?? null;
  },
  json: (address: string, signal?: AbortSignal) => request<unknown>("GET", address, { signal }),
  deleteSession: (session: string) => request<undefined>("DELETE", `/sessions/${id(session)}`),
  verify: (session: string) =>
    request<{ ok: boolean; frames: number; problems: string[] }>(
      "GET",
      `/sessions/${id(session)}/verify`,
    ),
  annotate: (session: string, text: string, seq: number | null) =>
    request<Annotation>("POST", `/sessions/${id(session)}/annotations`, { json: { text, seq } }),
  importBundle: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<SessionRecord>("POST", "/sessions/import", { form });
  },
  compare: (query: Comparison, signal?: AbortSignal) =>
    request<RegressionReport>("GET", "/compare", { query: { ...query }, signal }),
  investigate: (query: Comparison, signal?: AbortSignal) =>
    request<Investigation>("GET", "/investigate", { query: { ...query }, signal }),
  testCauses: (json: Comparison) => request<Job>("POST", "/investigations", { json }),
  replay: (session: string, body: ReplayRequest) =>
    request<Job>("POST", `/sessions/${id(session)}/replays`, { json: body }),
  compareModels: (body: CompareRequest) => request<Job>("POST", "/comparisons", { json: body }),
  job: (job: string, signal?: AbortSignal) => request<Job>("GET", `/jobs/${id(job)}`, { signal }),
  cancelJob: (job: string) => request<undefined>("DELETE", `/jobs/${id(job)}`),
};

export const mediaPath = (session: string, seq: number, side: "input" | "output"): string =>
  `/sessions/${id(session)}/frames/${seq}/${side}`;
