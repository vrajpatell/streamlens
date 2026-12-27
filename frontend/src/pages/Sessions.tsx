import { useRef } from "react";
import {
  Button,
  Empty,
  ErrorNote,
  Page,
  Panel,
  Scroll,
  StateLabel,
  linkClass,
} from "../components/ui";
import type { ServerInfo } from "../generated/api";
import { api } from "../lib/api";
import { bytes, dateTime, number, plural, seconds } from "../lib/format";
import { useAction, useDebounced, useLoad } from "../lib/hooks";
import { link, navigate, useRoute } from "../lib/router";

const PAGE = 25;
const COLUMNS = [
  { key: "name", title: "Session" },
  { key: null, title: "Stream" },
  { key: null, title: "Status" },
  { key: "frames", title: "Frames", right: true },
  { key: "duration", title: "Duration", right: true },
  { key: "size", title: "Size", right: true },
  { key: "created", title: "Recorded" },
];

export function Sessions({ info }: { info: ServerInfo }) {
  const { params, setParams } = useRoute();
  const file = useRef<HTMLInputElement>(null);
  const action = useAction();
  const text = params.get("q") ?? "";
  const filters = {
    query: useDebounced(text, 200),
    status: params.get("status") ?? "",
    kind: params.get("kind") ?? "",
    stream: params.get("stream") ?? "",
    sort: params.get("sort") ?? "created",
    order: params.get("order") ?? "desc",
    offset: Number(params.get("offset") ?? 0),
    limit: PAGE,
  };
  const { data, error, loading, reload } = useLoad(
    JSON.stringify(filters),
    (signal) => api.sessions(filters, signal),
    5000,
  );
  const filtered = Boolean(text || filters.status || filters.kind || filters.stream);
  const set = (key: string, value: string): void => setParams({ [key]: value, offset: null });

  return (
    <Page
      title="Sessions"
      intro="Recorded runs with their inputs, results, configuration, and environment."
      actions={
        !info.read_only && (
          <>
            <input
              ref={file}
              type="file"
              accept=".slens"
              className="sr-only"
              aria-label="Session bundle"
              tabIndex={-1}
              onChange={(e) => {
                const bundle = e.target.files?.[0];
                e.target.value = ""; // choosing the same file again must work
                if (!bundle) return;
                void action.run(async () => {
                  const imported = await api.importBundle(bundle);
                  navigate(link(`sessions/${imported.id}`));
                });
              }}
            />
            <Button disabled={action.busy} onClick={() => file.current?.click()}>
              {action.busy ? "Importing…" : "Import bundle"}
            </Button>
          </>
        )
      }
    >
      <ErrorNote error={action.error} />
      <search className="flex flex-wrap gap-2">
        <input
          type="search"
          aria-label="Search by name, id, or stream"
          placeholder="Search by name, id, or stream"
          className="field max-w-80 flex-[1_1_15rem]"
          value={text}
          onChange={(e) => set("q", e.target.value)}
        />
        <Filter
          label="Status"
          value={filters.status}
          options={["complete", "recording", "interrupted", "failed"]}
          onChange={(v) => set("status", v)}
        />
        <Filter
          label="Kind"
          value={filters.kind}
          options={["run", "live", "replay", "import"]}
          onChange={(v) => set("kind", v)}
        />
        <Filter
          label="Stream"
          value={filters.stream}
          options={info.streams.map((s) => s.name)}
          onChange={(v) => set("stream", v)}
        />
      </search>
      <ErrorNote error={error} onRetry={reload} />
      <Panel flush>
        <Scroll label="Recorded sessions" busy={loading}>
          <table className="grid-table">
            <caption className="sr-only">Recorded sessions</caption>
            <thead>
              <tr>
                {COLUMNS.map((column) => {
                  const sorted = column.key !== null && filters.sort === column.key;
                  return (
                    <th
                      key={column.title}
                      className={column.right ? "right" : ""}
                      aria-sort={
                        sorted ? (filters.order === "asc" ? "ascending" : "descending") : undefined
                      }
                    >
                      {column.key === null ? (
                        column.title
                      ) : (
                        <button
                          type="button"
                          className="hover:text-ink"
                          onClick={() =>
                            setParams({
                              sort: column.key,
                              order: sorted && filters.order === "desc" ? "asc" : "desc",
                              offset: null,
                            })
                          }
                        >
                          {column.title}
                          <span aria-hidden="true">
                            {sorted ? (filters.order === "asc" ? " ↑" : " ↓") : ""}
                          </span>
                        </button>
                      )}
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {data?.sessions.map((s) => (
                <tr key={s.id} className="hover:bg-raised">
                  <td className="max-w-96 min-w-48">
                    <a className={linkClass} href={link(`sessions/${s.id}`)}>
                      {s.name}
                    </a>
                    <div className="num text-xs text-faint">
                      {s.id} · {s.kind}
                    </div>
                  </td>
                  <td>{s.stream}</td>
                  <td>
                    <StateLabel value={s.status} />
                  </td>
                  <td className="num right">{number(s.frames)}</td>
                  <td className="num right">{seconds(s.duration_s)}</td>
                  <td className="num right">{bytes(s.storage_bytes)}</td>
                  <td className="whitespace-nowrap">{dateTime(s.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
        {data?.sessions.length === 0 && (
          <Empty>
            {filtered
              ? "No session matches these filters."
              : "Nothing recorded yet. Tick “Record this session” in the playground, or use sl.record() in Python."}
          </Empty>
        )}
        {!data && loading && <Empty>Loading sessions…</Empty>}
      </Panel>
      {data && data.total > 0 && (
        <nav aria-label="Result pages" className="flex items-center justify-between gap-2">
          <span className="text-soft">{plural(data.total, "session")}</span>
          <div className="flex gap-2">
            <Button
              disabled={filters.offset === 0}
              onClick={() => setParams({ offset: Math.max(0, filters.offset - PAGE) || null })}
            >
              Previous
            </Button>
            <Button
              disabled={filters.offset + PAGE >= data.total}
              onClick={() => setParams({ offset: filters.offset + PAGE })}
            >
              Next
            </Button>
          </div>
        </nav>
      )}
    </Page>
  );
}

export function Filter({
  label,
  value,
  options,
  onChange,
  any = `Any ${label.toLowerCase()}`,
}: {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
  any?: string;
}) {
  return (
    <select
      aria-label={label}
      className="field max-w-44"
      value={value}
      onChange={(e) => onChange(e.target.value)}
    >
      <option value="">{any}</option>
      {options.map((o) => (
        <option key={o}>{o}</option>
      ))}
    </select>
  );
}
