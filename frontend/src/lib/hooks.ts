import { useCallback, useEffect, useRef, useState } from "react";
import type { Job } from "../generated/api";
import { api } from "./api";

export interface Loaded<T> {
  data: T | undefined;
  error: Error | undefined;
  /** True while a request is running. `data` keeps the previous value meanwhile. */
  loading: boolean;
  reload: () => void;
}

export const asError = (value: unknown): Error =>
  value instanceof Error ? value : new Error(String(value));

/**
 * Load data for `key`. A null key loads nothing. With `every`, the request repeats that many
 * milliseconds after the previous one finished, and pauses while the page is hidden.
 */
export function useLoad<T>(
  key: string | null,
  load: (signal: AbortSignal) => Promise<T>,
  every?: number,
): Loaded<T> {
  const [state, setState] = useState<{ key: string | null; data?: T; error?: Error }>({ key });
  const [loading, setLoading] = useState(key !== null);
  const [version, setVersion] = useState(0);
  const latest = useRef(load);
  useEffect(() => {
    latest.current = load;
  });

  useEffect(() => {
    if (key === null) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const run = async (): Promise<void> => {
      if (every === undefined || !document.hidden) {
        setLoading(true);
        try {
          const data = await latest.current(controller.signal);
          if (controller.signal.aborted) return;
          setState({ key, data });
        } catch (error) {
          if (controller.signal.aborted) return;
          setState((old) => ({
            key,
            data: old.key === key ? old.data : undefined,
            error: asError(error),
          }));
        }
        setLoading(false);
      }
      if (every !== undefined) timer = setTimeout(() => void run(), every);
    };
    void run();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [key, every, version]);

  const reload = useCallback(() => setVersion((v) => v + 1), []);
  const current = state.key === key;
  return {
    data: current ? state.data : undefined,
    error: current ? state.error : undefined,
    loading: key !== null && (loading || !current),
    reload,
  };
}

/** Run something in response to a click and keep its progress and failure. */
export function useAction(): {
  busy: boolean;
  error: Error | undefined;
  run: (action: () => Promise<void>) => Promise<void>;
  clear: () => void;
} {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error>();
  const run = useCallback(async (action: () => Promise<void>) => {
    setBusy(true);
    setError(undefined);
    try {
      await action();
    } catch (failure) {
      setError(asError(failure));
    } finally {
      setBusy(false);
    }
  }, []);
  const clear = useCallback(() => setError(undefined), []);
  return { busy, error, run, clear };
}

/** Follow a background job until it finishes. */
export function useJob(jobId: string | null, onDone?: (job: Job) => void): Job | undefined {
  const [finished, setFinished] = useState<string>();
  const done = finished === jobId;
  const { data } = useLoad(jobId, (signal) => api.job(jobId ?? "", signal), done ? undefined : 250);
  const callback = useRef(onDone);
  useEffect(() => {
    callback.current = onDone;
  });
  useEffect(() => {
    if (data && data.status !== "running" && !done) {
      setFinished(data.id);
      callback.current?.(data);
    }
  }, [data, done]);
  return data;
}

/** Call `handler` for keys pressed outside of form controls. */
export function useKeys(handler: (event: KeyboardEvent) => void): void {
  const latest = useRef(handler);
  useEffect(() => {
    latest.current = handler;
  });
  useEffect(() => {
    const listen = (event: KeyboardEvent): void => {
      const target = event.target as HTMLElement;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (target.closest("input, select, textarea, [contenteditable], dialog")) return;
      latest.current(event);
    };
    window.addEventListener("keydown", listen);
    return () => window.removeEventListener("keydown", listen);
  }, []);
}

export function useDebounced<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), ms);
    return () => clearTimeout(timer);
  }, [value, ms]);
  return settled;
}
