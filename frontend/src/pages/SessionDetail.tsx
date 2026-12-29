import { useMemo, useState } from "react";
import type { ReactNode } from "react";
import { LineChart } from "../components/charts";
import { inputImage, RecordedPayload } from "../components/payload";
import { FrameStrip, StripLegend, markOf } from "../components/timeline";
import {
  Button,
  ErrorNote,
  Facts,
  Field,
  Page,
  Panel,
  Readouts,
  StateLabel,
  Status,
  linkClass,
} from "../components/ui";
import type { FrameRecord, ServerInfo, SessionRecord, Timeline } from "../generated/api";
import { api, url } from "../lib/api";
import { bytes, dateTime, ms, number, percent, plural, seconds, text } from "../lib/format";
import { useAction, useKeys, useLoad } from "../lib/hooks";
import { link, navigate, useRoute } from "../lib/router";

export function SessionDetail({ id, info }: { id: string; info: ServerInfo }) {
  const session = useLoad(`session ${id}`, (signal) => api.session(id, signal));
  const timeline = useLoad(`timeline ${id}`, (signal) => api.timeline(id, signal));
  const replays = useLoad(`replays ${id}`, (signal) => api.sessions({ parent_id: id }, signal));
  const action = useAction();
  const [verdict, setVerdict] = useState<{ ok: boolean; problems: string[] }>();
  const [confirming, setConfirming] = useState(false);
  const record = session.data;
  if (!record) {
    return (
      <Page title="Session">
        {session.error ? (
          <ErrorNote error={session.error} />
        ) : (
          <p className="text-soft">Loading…</p>
        )}
      </Page>
    );
  }
  return (
    <Page
      title={record.name}
      intro={
        <>
          {record.stream}, {dateTime(record.created_at)}.{" "}
          <a className={linkClass} href={link("sessions")}>
            All sessions
          </a>
        </>
      }
      actions={
        <>
          <a
            href={link("replay", {
              baseline: record.parent_id ?? record.id,
              ...(record.parent_id && { candidate: record.id }),
            })}
            className="inline-flex h-8 items-center rounded bg-accent px-3 font-medium text-on-accent hover:brightness-110"
          >
            {record.parent_id ? "Compare with original" : "Replay"}
          </a>
          <Button
            disabled={action.busy}
            onClick={() => void action.run(async () => setVerdict(await api.verify(id)))}
          >
            Verify
          </Button>
          <a
            href={url(`/sessions/${encodeURIComponent(id)}/export`)}
            className="inline-flex h-8 items-center rounded border border-line-strong bg-panel px-3 hover:bg-raised"
          >
            Export
          </a>
          {!info.read_only &&
            (confirming ? (
              <>
                <Button
                  kind="danger"
                  disabled={action.busy}
                  onClick={() =>
                    void action.run(async () => {
                      await api.deleteSession(id);
                      navigate(link("sessions"));
                    })
                  }
                >
                  Delete permanently
                </Button>
                <Button onClick={() => setConfirming(false)}>Keep</Button>
              </>
            ) : (
              <Button kind="danger" onClick={() => setConfirming(true)}>
                Delete
              </Button>
            ))}
        </>
      }
    >
      <ErrorNote error={action.error} />
      {verdict && (
        <div role="status">
          <Status tone={verdict.ok ? "good" : "bad"}>
            {verdict.ok
              ? "Every stored payload matches its checksum."
              : `The recording is damaged: ${verdict.problems.slice(0, 3).join("; ")}`}
          </Status>
        </div>
      )}
      {record.warnings.map((warning) => (
        <Status key={warning} tone="warn">
          {warning}
        </Status>
      ))}
      <Overview record={record} />
      {timeline.data && timeline.data.points.length > 0 && (
        <Frames
          record={record}
          timeline={timeline.data}
          info={info}
          onAnnotated={timeline.reload}
        />
      )}
      <ErrorNote error={timeline.error} onRetry={timeline.reload} />
      <div className="grid gap-3 lg:grid-cols-2">
        <Panel title="Model and configuration">
          <Facts items={entries({ ...record.model, ...record.config })} />
        </Panel>
        <Panel title="Environment">
          <Facts items={entries(record.environment)} />
        </Panel>
      </div>
      {replays.data && replays.data.total > 0 && (
        <Panel title="Replays of this session">
          <ul className="flex flex-col gap-1">
            {replays.data.sessions.map((replay) => (
              <li key={replay.id}>
                <a
                  className={linkClass}
                  href={link("replay", { baseline: id, candidate: replay.id })}
                >
                  {replay.name}
                </a>{" "}
                <span className="text-faint">{dateTime(replay.created_at)}</span>
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </Page>
  );
}

function entries(value: Record<string, unknown>): [string, ReactNode][] {
  return Object.entries(value)
    .filter(([, v]) => v !== null && v !== "")
    .map(([k, v]) => {
      if (typeof v === "object" && !Array.isArray(v)) {
        const inner = Object.entries(v as object).map(([a, b]) => `${a} ${text(b)}`);
        return [k.replaceAll("_", " "), inner.join(", ")];
      }
      return [k.replaceAll("_", " "), text(v)];
    });
}

function Overview({ record }: { record: SessionRecord }) {
  const { metrics, counters } = record;
  return (
    <>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        <StateLabel value={record.status} />
        <span className="text-soft">
          {record.inputs_recorded ? "Inputs recorded; can be replayed" : "Inputs not recorded"}
        </span>
      </div>
      <Readouts
        items={[
          { name: "Frames", value: number(record.frames) },
          { name: "Duration", value: seconds(record.duration_s) },
          { name: "Processing p50", value: ms(metrics?.latency["processing"]?.p50) },
          { name: "Processing p95", value: ms(metrics?.latency["processing"]?.p95) },
          { name: "Errors", value: number(counters.errors + counters.timeouts) },
          { name: "Dropped", value: metrics ? percent(metrics.dropped_ratio) : "–" },
          { name: "Stored", value: bytes(record.storage_bytes) },
        ]}
      />
    </>
  );
}

function Frames({
  record,
  timeline,
  info,
  onAnnotated,
}: {
  record: SessionRecord;
  timeline: Timeline;
  info: ServerInfo;
  onAnnotated: () => void;
}) {
  const { params, setParams } = useRoute();
  const { points } = timeline;
  const wanted = Number(params.get("frame") ?? points[0]?.seq ?? 0);
  const found = points.findIndex((p) => p.seq >= wanted);
  const index = found < 0 ? points.length - 1 : found;
  const point = points[index];
  const go = (next: number): void => {
    const target = points[Math.min(points.length - 1, Math.max(0, next))];
    if (target) setParams({ frame: target.seq });
  };
  useKeys((event) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (step === undefined) return;
    event.preventDefault();
    go(index + step * (event.shiftKey ? 10 : 1));
  });
  const lanes = useMemo(() => [{ name: "Result", marks: points.map(markOf) }], [points]);
  const annotated = useMemo(() => {
    const position = new Map(points.map((p, i) => [p.seq, i]));
    return timeline.annotations.flatMap((a) => {
      const at = a.seq === null ? undefined : position.get(a.seq);
      return at === undefined ? [] : [at];
    });
  }, [points, timeline.annotations]);
  const series = useMemo(
    () => [
      {
        name: "Processing time",
        color: "var(--baseline)",
        points: points.map((p) => ({ x: p.seq, y: p.ms })),
      },
    ],
    [points],
  );
  const frame = useLoad(point ? `${record.id} ${point.seq}` : null, (signal) =>
    api.frame(record.id, point?.seq ?? 0, signal),
  );
  // Keep showing the previous frame while the next one loads, so that scrubbing does not flicker.
  const [shown, setShown] = useState<FrameRecord>();
  if (frame.data && frame.data !== shown) setShown(frame.data);

  return (
    <>
      <Panel title="Frames">
        <FrameStrip
          lanes={lanes}
          seqs={points.map((p) => p.seq)}
          index={index}
          onIndex={go}
          annotated={annotated}
          legend={<StripLegend show={["ok", "failed", "dropped"]} />}
        />
        <LineChart
          label="Processing time per frame"
          series={series}
          format={(v) => ms(v)}
          height={120}
          selected={point?.seq}
          onSelect={(seq) => setParams({ frame: seq })}
        />
      </Panel>
      <ErrorNote error={frame.error} />
      {shown && (
        <div className="grid gap-3 lg:grid-cols-2 xl:grid-cols-3">
          <Panel title={`Input of frame ${number(shown.seq)}`}>
            <RecordedPayload
              session={record.id}
              seq={shown.seq}
              side="input"
              payload={shown.input}
            />
          </Panel>
          <Panel title="Output">
            {shown.error ? (
              <ErrorNote error={new Error(shown.error.message)} />
            ) : (
              <RecordedPayload
                session={record.id}
                seq={shown.seq}
                side="output"
                payload={shown.output}
                image={inputImage(record.id, shown.seq, shown.input)}
              />
            )}
            {shown.error?.traceback && (
              <pre className="num mt-2 max-h-60 overflow-auto text-xs">{shown.error.traceback}</pre>
            )}
          </Panel>
          <Panel title="Details">
            <FrameFacts frame={shown} />
          </Panel>
        </div>
      )}
      <Notes
        key={point?.seq}
        record={record}
        timeline={timeline}
        seq={point?.seq ?? null}
        readOnly={info.read_only}
        onAnnotated={onAnnotated}
        onOpen={(seq) => setParams({ frame: seq })}
      />
    </>
  );
}

export function FrameFacts({ frame }: { frame: FrameRecord }) {
  const t = frame.timing;
  const items: [string, ReactNode][] = [
    ["status", <StateLabel key="s" value={frame.status} />],
    ["trace", frame.trace_id],
    ["timestamp", seconds(frame.timestamp)],
  ];
  if (frame.label !== null) items.push(["true label", text(frame.label)]);
  if (frame.drop_reason) items.push(["dropped because", frame.drop_reason]);
  if (t) {
    items.push(
      ["queue wait", ms(t.queue_ms)],
      ["preprocess", ms(t.preprocess_ms)],
      ["inference", ms(t.inference_ms)],
      ["postprocess", ms(t.postprocess_ms)],
    );
    if (t.first_output_ms !== null) items.push(["first output", ms(t.first_output_ms)]);
    for (const [name, value] of Object.entries(t.stages)) items.push([name, ms(value)]);
  }
  return <Facts items={items} />;
}

function Notes({
  record,
  timeline,
  seq,
  readOnly,
  onAnnotated,
  onOpen,
}: {
  record: SessionRecord;
  timeline: Timeline;
  seq: number | null;
  readOnly: boolean;
  onAnnotated: () => void;
  onOpen: (seq: number) => void;
}) {
  const [draft, setDraft] = useState("");
  const { busy, error, run } = useAction();
  const { annotations } = timeline;
  if (readOnly && annotations.length === 0) return null;
  return (
    <Panel title={annotations.length > 0 ? plural(annotations.length, "note") : "Notes"}>
      <div className="flex flex-col gap-3">
        {annotations.length > 0 && (
          <ul className="flex flex-col gap-1">
            {annotations.map((note) => (
              <li key={note.id}>
                {note.seq !== null && (
                  <button
                    type="button"
                    className={`${linkClass} num`}
                    onClick={() => onOpen(note.seq ?? 0)}
                  >
                    Frame {number(note.seq)}
                  </button>
                )}{" "}
                {note.text}
              </li>
            ))}
          </ul>
        )}
        <ErrorNote error={error} />
        {!readOnly && (
          <form
            className="flex flex-wrap items-end gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              void run(async () => {
                await api.annotate(record.id, draft.trim(), seq);
                setDraft("");
                onAnnotated();
              });
            }}
          >
            <div className="min-w-48 flex-1">
              <Field label={`Add a note to frame ${number(seq)}`}>
                {(id) => (
                  <input
                    id={id}
                    className="field"
                    maxLength={2000}
                    value={draft}
                    onChange={(e) => setDraft(e.target.value)}
                  />
                )}
              </Field>
            </div>
            <Button type="submit" disabled={busy || !draft.trim()}>
              Add note
            </Button>
          </form>
        )}
      </div>
    </Panel>
  );
}
