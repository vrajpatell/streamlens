import { useCallback, useMemo, useSyncExternalStore } from "react";

/** Hash routes work below any mount point without server configuration. */
export interface Route {
  path: string[];
  params: URLSearchParams;
}

const subscribe = (listener: () => void): (() => void) => {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
};

export function useRoute(): Route & {
  /** Change query parameters without adding a history entry. */
  setParams: (changes: Record<string, string | number | null>) => void;
} {
  const hash = useSyncExternalStore(subscribe, () => window.location.hash);
  const setParams = useCallback((changes: Record<string, string | number | null>) => {
    const [path = "", query = ""] = window.location.hash.split("?");
    const next = new URLSearchParams(query);
    for (const [key, value] of Object.entries(changes)) {
      if (value === null || value === "") next.delete(key);
      else next.set(key, String(value));
    }
    const text = next.toString();
    window.history.replaceState(null, "", `${path || "#/"}${text ? `?${text}` : ""}`);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  }, []);
  return useMemo(() => {
    const [path = "", query = ""] = hash.replace(/^#\/?/, "").split("?");
    return {
      path: path.split("/").filter(Boolean).map(decodeURIComponent),
      params: new URLSearchParams(query),
      setParams,
    };
  }, [hash, setParams]);
}

export function link(path: string, params: Record<string, string | number> = {}): string {
  const query = new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]));
  const text = query.toString();
  return `#/${path}${text ? `?${text}` : ""}`;
}

export function navigate(to: string): void {
  window.location.hash = to;
}
