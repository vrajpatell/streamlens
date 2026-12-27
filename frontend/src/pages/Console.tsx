import { useEffect, useRef, useState } from "react";
import { Button, Empty, ErrorNote, Facts, Page, Panel, Status, type Tone } from "../components/ui";
import type { LogEntry, ServerInfo } from "../generated/api";
import { api, base } from "../lib/api";
import { clock, number, text as asText } from "../lib/format";
import { asError } from "../lib/hooks";
import { useRoute } from "../lib/router";
import { Filter } from "./Sessions";

const MAX_ENTRIES = 1000;
const LEVELS: Record<string, Tone> = {
  debug: "neutral",
  info: "neutral",
  warning: "warn",
  error: "bad",
};

/** Follow the server log, keeping a bounded number of entries. */
function useLogs(paused: boolean): { entries: LogEntry[]; error?: Error } {
  const [entries, setEntries] = useState<LogEntry[]>([]);
  const [error, setError] = useState<Error>();
  const last = useRef(-1);
  useEffect(() => {
    if (paused) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async (): Promise<void> => {
      try {
        const query = { after: last.current, limit: MAX_ENTRIES };
        const fresh = await api.logs(query, controller.signal);
        if (fresh.length > 0) {
          last.current = fresh.at(-1)?.id ?? last.current;
          setEntries((old) => [...old, ...fresh].slice(-MAX_ENTRIES));
        }
        setError(undefined);
      } catch (failure) {
        if (controller.signal.aborted) return;
        setError(asError(failure));
      }
      timer = setTimeout(() => void poll(), 1000);
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [paused]);
  return { entries, error };
}

export function Console({ info }: { info: ServerInfo }) {
  const { params, setParams } = useRoute();
  const [paused, setPaused] = useState(false);
  const [cleared, setCleared] = useState(-1);
  const { entries, error } = useLogs(paused);
  const text = params.get("q") ?? "";
  const level = params.get("level") ?? "";
  const session = params.get("session") ?? "";
  const needle = text.toLowerCase();
  const shown = entries
    .filter(
      (e) =>
        e.id > cleared &&
        (!level || e.level === level) &&
        (!session || e.session_id === session) &&
        (!needle || `${e.event} ${e.message} ${e.trace_id ?? ""}`.toLowerCase().includes(needle)),
    )
    .reverse();
  const known = [...new Set(entries.flatMap((e) => (e.session_id ? [e.session_id] : [])))];
  if (session && !known.includes(session)) known.push(session);

  return (
    <Page title="Console" intro="Server events with their session and trace, newest first.">
      <ErrorNote error={error} />
      <search className="flex flex-wrap gap-2">
        <input
          type="search"
          aria-label="Search messages and traces"
          placeholder="Search messages and traces"
          className="field max-w-80 flex-[1_1_15rem]"
          value={text}
          onChange={(e) => setParams({ q: e.target.value })}
        />
        <Filter
          label="Level"
          value={level}
          options={["info", "warning", "error"]}
          onChange={(v) => setParams({ level: v })}
        />
        <Filter
          label="Session"
          value={session}
          options={known}
          onChange={(v) => setParams({ session: v })}
        />
        <Button onClick={() => setPaused(!paused)}>{paused ? "Follow" : "Pause"}</Button>
        <Button onClick={() => setCleared(entries.at(-1)?.id ?? -1)}>Clear</Button>
      </search>
      <Panel title={`${number(shown.length)} events`} flush>
        {shown.length === 0 ? (
          <Empty>No events match.</Empty>
        ) : (
          <ol className="divide-y divide-line">
            {shown.slice(0, 300).map((entry) => (
              <Entry key={entry.id} entry={entry} />
            ))}
          </ol>
        )}
      </Panel>
      <div className="grid gap-3 lg:grid-cols-2">
        <Panel title="Connect to this server">
          <Facts
            items={[
              ["protocol", `version ${info.protocol_version}`],
              ["WebSocket", `${base().replace(/^http/, "ws")}/ws`],
              ["API description", <ApiLink key="docs" />],
              ["largest message", `${number(info.max_payload_bytes)} bytes`],
            ]}
          />
        </Panel>
        <Panel title="Streams">
          <ul className="flex flex-col gap-1">
            {info.streams.map((s) => (
              <li key={s.name}>
                <strong>{s.name}</strong>{" "}
                <span className="num text-soft">
                  {s.input} → {s.output}
                </span>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </Page>
  );
}

const ApiLink = () => (
  <a className="underline" href={`${base()}/api/openapi.json`}>
    {base()}/api/openapi.json
  </a>
);

function Entry({ entry }: { entry: LogEntry }) {
  const { traceback, ...data } = entry.data;
  const details: [string, string][] = [
    ...(entry.session_id ? [["session", entry.session_id] as [string, string]] : []),
    ...(entry.trace_id ? [["trace", entry.trace_id] as [string, string]] : []),
    ...(entry.seq !== null ? [["input", String(entry.seq)] as [string, string]] : []),
    ...Object.entries(data)
      .filter(([, v]) => v !== null)
      .map(([k, v]): [string, string] => [k, asText(v)]),
  ];
  const line = (
    <span className="inline-grid w-[calc(100%-1.5rem)] gap-x-3 align-top sm:grid-cols-[7rem_5.5rem_11rem_minmax(0,1fr)]">
      <span className="num text-faint">{clock(entry.time)}</span>
      <Status tone={LEVELS[entry.level] ?? "neutral"}>{entry.level}</Status>
      <span className="num truncate text-soft">{entry.event}</span>
      <span className="min-w-0 break-words">{entry.message}</span>
    </span>
  );
  return (
    <li className="px-3 py-1.5 hover:bg-raised">
      {details.length === 0 && !traceback ? (
        <div className="pl-[1.1rem]">{line}</div>
      ) : (
        <details>
          <summary>{line}</summary>
          <div className="py-2 pl-5">
            <Facts items={details} />
            {typeof traceback === "string" && (
              <pre className="num mt-2 max-h-80 overflow-auto text-xs">{traceback}</pre>
            )}
          </div>
        </details>
      )}
    </li>
  );
}
