import { useEffect, useMemo, useState } from "react";
import { LineChart } from "../components/charts";
import { inputImage, RecordedPayload } from "../components/payload";
import { FrameStrip, StripLegend, markOf, type Mark } from "../components/timeline";
import {
  Button,
  Empty,
  ErrorNote,
  Field,
  Page,
  Panel,
  Readouts,
  StateLabel,
  Status,
  linkClass,
} from "../components/ui";
import type {
  FrameRecord,
  RegressionReport,
  ServerInfo,
  SessionRecord,
  Timeline,
} from "../generated/api";
import { api, url } from "../lib/api";
import { ms, number, percent } from "../lib/format";
import { asError, useAction, useJob, useKeys, useLoad } from "../lib/hooks";
import { useRoute } from "../lib/router";
import { FrameFacts } from "./SessionDetail";
import { Why } from "./Why";

/** Offered as the lowest score of a label that counts. */
const SCORES = [0.5, 0.6, 0.7, 0.8, 0.9];

function scoreOf(text: string | null): number | undefined {
  const score = Number(text ?? "");
  return text && Number.isFinite(score) && score >= 0 ? score : undefined;
}

export function Replay({ info }: { info: ServerInfo }) {
  const { params, setParams } = useRoute();
  const baseline = params.get("baseline") ?? "";
  const candidate = params.get("candidate") ?? "";
  const labelsAbove = scoreOf(params.get("labels"));
  const sessions = useLoad("replay sessions", (signal) => api.sessions({ limit: 500 }, signal));
  const originals = sessions.data?.sessions.filter((s) => s.kind !== "replay") ?? [];
  const chosen = sessions.data?.sessions.find((s) => s.id === baseline);
  // A run next to the baseline in the playground is no replay of it, but saw the same inputs.
  const runs =
    sessions.data?.sessions.filter(
      (s) => baseline && (s.parent_id === baseline || (s.id === candidate && s.id !== baseline)),
    ) ?? [];

  // Without a choice, open the newest replay: the most likely thing to look at.
  const newest = sessions.data?.sessions.find((s) => s.kind === "replay" && s.parent_id);
  useEffect(() => {
    if (!baseline && newest?.parent_id) {
      setParams({ baseline: newest.parent_id, candidate: newest.id });
    }
  }, [baseline, newest, setParams]);

  return (
    <Page
      title="Replay"
      intro="Send the recorded inputs through another version and find the first frame that changes."
    >
      <ErrorNote error={sessions.error} onRetry={sessions.reload} />
      <div className="flex flex-wrap items-end gap-3">
        <div className="w-full max-w-72">
          <Field label="Baseline session">
            {(id) => (
              <select
                id={id}
                className="field"
                value={baseline}
                onChange={(e) =>
                  setParams({
                    baseline: e.target.value,
                    candidate: null,
                    labels: null,
                    frame: null,
                  })
                }
              >
                <option value="">Choose…</option>
                {originals.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
              </select>
            )}
          </Field>
        </div>
        <div className="w-full max-w-72">
          <Field label="Replayed run">
            {(id) => (
              <select
                id={id}
                className="field"
                value={candidate}
                disabled={runs.length === 0}
                onChange={(e) => setParams({ candidate: e.target.value, frame: null })}
              >
                <option value="">{runs.length === 0 ? "None yet" : "Choose…"}</option>
                {runs.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
              </select>
            )}
          </Field>
        </div>
        {chosen?.output_kind === "predictions" && candidate && (
          <div className="w-full max-w-72">
            <Field label="What to compare">
              {(id) => (
                <select
                  id={id}
                  className="field"
                  value={labelsAbove ?? ""}
                  onChange={(e) => setParams({ labels: e.target.value || null, frame: null })}
                >
                  <option value="">Labels, scores, and boxes</option>
                  {[...new Set([...SCORES, ...(labelsAbove === undefined ? [] : [labelsAbove])])]
                    .sort()
                    .map((score) => (
                      <option key={score} value={score}>
                        Only labels scored above {score}
                      </option>
                    ))}
                </select>
              )}
            </Field>
          </div>
        )}
        {chosen && !info.read_only && (
          <NewReplay
            key={chosen.id}
            info={info}
            baseline={chosen}
            onFinished={(id) => {
              sessions.reload();
              setParams({ candidate: id, frame: null });
            }}
          />
        )}
      </div>
      {baseline && candidate ? (
        <Debugger
          key={`${baseline} ${candidate} ${labelsAbove}`}
          labelsAbove={labelsAbove}
          info={info}
          baseline={baseline}
          candidate={candidate}
        />
      ) : (
        <Panel>
          <Empty>
            {sessions.data && originals.length === 0
              ? "Record a session first; its inputs can then be replayed here."
              : "Choose a baseline, then replay it through a stream."}
          </Empty>
        </Panel>
      )}
    </Page>
  );
}

function NewReplay({
  info,
  baseline,
  onFinished,
}: {
  info: ServerInfo;
  baseline: SessionRecord;
  onFinished: (session: string) => void;
}) {
  const streams = info.streams.filter((s) => s.output === baseline.output_kind);
  const [stream, setStream] = useState(
    streams.find((s) => s.name !== baseline.stream)?.name ?? streams[0]?.name ?? "",
  );
  const [jobId, setJobId] = useState<string | null>(null);
  const action = useAction();
  const job = useJob(jobId, (done) => {
    if (done.status === "succeeded" && done.session_id) onFinished(done.session_id);
  });
  if (!baseline.inputs_recorded) {
    return <p className="text-soft">Its inputs were not recorded, so it cannot be replayed.</p>;
  }
  if (streams.length === 0) {
    return <p className="text-soft">No stream here returns {baseline.output_kind}.</p>;
  }
  const running = action.busy || job?.status === "running";
  const failure = action.error ?? (job?.error ? new Error(job.error.message) : undefined);
  return (
    <form
      className="flex flex-wrap items-end gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        void action.run(async () => setJobId((await api.replay(baseline.id, { stream })).id));
      }}
    >
      <Field label="Replay through">
        {(id) => (
          <select
            id={id}
            className="field"
            value={stream}
            disabled={running}
            onChange={(e) => setStream(e.target.value)}
          >
            {streams.map((s) => (
              <option key={s.name}>{s.name}</option>
            ))}
          </select>
        )}
      </Field>
      <Button type="submit" kind="primary" disabled={running}>
        Replay
      </Button>
      {running && jobId && (
        <>
          <progress
            aria-label="Replay progress"
            className="h-8 w-32 accent-[var(--accent)]"
            value={job?.done ?? 0}
            max={job?.total ?? 1}
          />
          <Button onClick={() => void action.run(() => api.cancelJob(jobId))}>Cancel</Button>
        </>
      )}
      <ErrorNote error={failure} />
    </form>
  );
}

interface Pair {
  info: ServerInfo;
  labelsAbove: number | undefined;
  report: RegressionReport;
  first: Timeline;
  second: Timeline;
  names: [SessionRecord, SessionRecord];
}

function Debugger({
  info,
  labelsAbove,
  baseline,
  candidate,
}: {
  info: ServerInfo;
  labelsAbove: number | undefined;
  baseline: string;
  candidate: string;
}) {
  const { data, error, reload } = useLoad(
    `${baseline} ${candidate} ${labelsAbove}`,
    async (signal) => {
      const [report, first, second, a, b] = await Promise.all([
        api.compare({ baseline, candidate, labels_above: labelsAbove }, signal),
        api.timeline(baseline, signal),
        api.timeline(candidate, signal),
        api.session(baseline, signal),
        api.session(candidate, signal),
      ]);
      return { report, first, second, names: [a, b] } satisfies Omit<Pair, "info" | "labelsAbove">;
    },
  );
  if (error) return <ErrorNote error={asError(error)} onRetry={reload} />;
  if (!data) return <p className="text-soft">Comparing frames…</p>;
  return <Result info={info} labelsAbove={labelsAbove} {...data} />;
}

export function divergentIndexes(seqs: number[], ranges: [number, number][]): Set<number> {
  const result = new Set<number>();
  let r = 0;
  seqs.forEach((seq, index) => {
    while (r < ranges.length && (ranges[r]?.[1] ?? 0) < seq) r++;
    const range = ranges[r];
    if (range && seq >= range[0]) result.add(index);
  });
  return result;
}

function Result({ info, labelsAbove, report, first, second, names }: Pair) {
  const { params, setParams } = useRoute();
  const seqs = useMemo(
    () => [...new Set([...first.points, ...second.points].map((p) => p.seq))].sort((a, b) => a - b),
    [first, second],
  );
  const divergent = useMemo(
    () => divergentIndexes(seqs, report.divergent_ranges),
    [seqs, report.divergent_ranges],
  );
  const lanes = useMemo(() => {
    const marks = (timeline: Timeline, candidate: boolean): Mark[] => {
      const bySeq = new Map(timeline.points.map((p) => [p.seq, p]));
      return seqs.map((seq, index) => {
        const point = bySeq.get(seq);
        if (!point) return "missing";
        const mark = markOf(point);
        return candidate && mark === "same" && divergent.has(index) ? "diverged" : mark;
      });
    };
    return [
      { name: "Baseline", marks: marks(first, false) },
      { name: "Replay", marks: marks(second, true) },
    ];
  }, [first, second, seqs, divergent]);
  const series = useMemo(
    () => [
      {
        name: `Baseline (${names[0].stream})`,
        color: "var(--baseline)",
        points: first.points.map((p) => ({ x: p.seq, y: p.ms })),
      },
      {
        name: `Replay (${names[1].stream})`,
        color: "var(--candidate)",
        points: second.points.map((p) => ({ x: p.seq, y: p.ms })),
      },
    ],
    [first, second, names],
  );
  const annotated = useMemo(
    () => first.annotations.flatMap((a) => (a.seq === null ? [] : [seqs.indexOf(a.seq)])),
    [first.annotations, seqs],
  );

  const wanted = Number(params.get("frame") ?? report.first_divergence?.seq ?? seqs[0] ?? 0);
  const index = Math.max(0, seqs.indexOf(wanted));
  const seq = seqs[index] ?? 0;
  const [playing, setPlaying] = useState(false);
  const go = (next: number): void => {
    const target = seqs[Math.min(seqs.length - 1, Math.max(0, next))];
    if (target !== undefined) setParams({ frame: target });
  };
  const jump = (direction: 1 | -1): void => {
    for (let i = index + direction; i >= 0 && i < seqs.length; i += direction) {
      // Stop at the start of each run of divergent frames, not at every frame of it.
      if (divergent.has(i) && !divergent.has(i - 1)) {
        go(i);
        return;
      }
    }
  };
  const atEnd = index >= seqs.length - 1;
  useEffect(() => {
    if (!playing) return;
    const next = seqs[index + 1];
    const timer = setTimeout(() => {
      if (next === undefined) setPlaying(false);
      else setParams({ frame: next });
    }, 60);
    return () => clearTimeout(timer);
  }, [playing, index, seqs, setParams]);
  useKeys((event) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (step !== undefined) go(index + step * (event.shiftKey ? 10 : 1));
    else if (event.key === "n") jump(1);
    else if (event.key === "p") jump(-1);
    else if (event.key === " " && !(event.target as HTMLElement).closest("button, a, summary")) {
      setPlaying((p) => !p);
    } else return;
    event.preventDefault();
  });
  const firstSeq = report.first_divergence?.seq;

  return (
    <>
      <Verdict report={report} baseline={names[0]} candidate={names[1]} labelsAbove={labelsAbove} />
      {(report.divergent > 0 || report.latency?.regression) && (
        <Why
          info={info}
          baseline={names[0]}
          candidate={names[1]}
          labelsAbove={labelsAbove}
          seq={seq}
          onSelect={(frame) => setParams({ frame })}
        />
      )}
      <Panel
        title={`Frame ${number(seq)}`}
        actions={
          <>
            <Button
              onClick={() => go(index - 1)}
              disabled={index === 0}
              aria-label="Previous frame"
            >
              ←
            </Button>
            <Button onClick={() => setPlaying(!playing)} disabled={atEnd && !playing}>
              {playing ? "Stop" : "Play"}
            </Button>
            <Button onClick={() => go(index + 1)} disabled={atEnd} aria-label="Next frame">
              →
            </Button>
            <Button
              kind={seq === firstSeq ? "plain" : "primary"}
              disabled={firstSeq === undefined}
              onClick={() => setParams({ frame: firstSeq ?? 0 })}
            >
              First divergence
            </Button>
          </>
        }
      >
        <FrameStrip
          lanes={lanes}
          seqs={seqs}
          index={index}
          onIndex={go}
          annotated={annotated}
          legend={<StripLegend show={["same", "diverged", "failed", "dropped"]} />}
        />
      </Panel>
      <SideBySide
        ids={[names[0].id, names[1].id]}
        seq={seq}
        diverged={divergent.has(index)}
        note={first.annotations.find((a) => a.seq === seq)?.text}
        message={report.divergences.find((d) => d.seq === seq)?.message}
      />
      <Panel title="Processing time per frame">
        <LineChart
          label="Processing time per frame, baseline and replay"
          series={series}
          format={(v) => ms(v)}
          selected={seq}
          onSelect={(x) => setParams({ frame: x })}
        />
      </Panel>
    </>
  );
}

function Verdict({
  report,
  baseline,
  candidate,
  labelsAbove,
}: {
  report: RegressionReport;
  baseline: SessionRecord;
  candidate: SessionRecord;
  labelsAbove: number | undefined;
}) {
  const latency = report.latency;
  return (
    <Panel
      title={
        <span className="flex flex-wrap items-center gap-x-2">
          Verdict: <StateLabel value={report.verdict} />
        </span>
      }
      actions={
        <a
          className={linkClass}
          href={url("/compare/report.md", {
            baseline: baseline.id,
            candidate: candidate.id,
            labels_above: labelsAbove,
          })}
        >
          Download report
        </a>
      }
    >
      <div className="flex flex-col gap-3">
        {report.reasons.length > 0 ? (
          <ul className="list-disc pl-5">
            {report.reasons.map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
        ) : (
          <p>All {number(report.compared)} compared outputs match within tolerance.</p>
        )}
        {report.input_mismatches > 0 && (
          <Status tone="warn">
            {number(report.input_mismatches)} inputs differ from the recording, so this is not an
            exact replay.
          </Status>
        )}
        <Readouts
          items={[
            { name: "Compared", value: number(report.compared) },
            { name: "Divergent", value: number(report.divergent) },
            { name: "First divergence", value: number(report.first_divergence?.seq) },
            { name: "Changed labels", value: number(report.label_changes) },
            { name: "New errors", value: number(report.new_errors) },
            {
              name: "Processing p50, ms",
              value: latency
                ? `${latency.baseline.p50.toFixed(2)} → ${latency.candidate.p50.toFixed(2)}`
                : "–",
            },
            // Accuracy exists only for inputs with known labels.
            ...(report.baseline_accuracy !== null
              ? [
                  {
                    name: "Accuracy",
                    value: `${percent(report.baseline_accuracy)} → ${percent(report.candidate_accuracy)}`,
                  },
                ]
              : []),
          ]}
        />
      </div>
    </Panel>
  );
}

function SideBySide({
  ids,
  seq,
  diverged,
  message,
  note,
}: {
  ids: [string, string];
  seq: number;
  diverged: boolean;
  message: string | undefined;
  note: string | undefined;
}) {
  const [a, b] = ids;
  const { data, error } = useLoad(`${a} ${b} ${seq}`, (signal) =>
    Promise.all([api.frame(a, seq, signal), api.frame(b, seq, signal)]),
  );
  const [shown, setShown] = useState<[FrameRecord | null, FrameRecord | null]>();
  if (data && data !== shown) setShown(data);
  if (error) return <ErrorNote error={error} />;
  if (!shown) return <p className="text-soft">Loading the frame…</p>;
  const [before, after] = shown;
  return (
    <>
      <div className="flex min-h-6 flex-wrap gap-x-4" role="status">
        <Status tone={diverged ? "warn" : "good"}>
          {diverged ? (message ?? "The output differs from the baseline.") : "Same output"}
        </Status>
        {note && <span className="text-soft">Note: {note}</span>}
      </div>
      <div className="grid gap-3 lg:grid-cols-3">
        <Panel title="Input">
          {before && (
            <RecordedPayload session={a} seq={before.seq} side="input" payload={before.input} />
          )}
        </Panel>
        {(
          [
            ["Baseline output", a, before],
            ["Replay output", b, after],
          ] as const
        ).map(([title, id, frame]) => (
          <Panel key={title} title={title}>
            {frame ? (
              <div className="flex flex-col gap-3">
                {frame.error ? (
                  <ErrorNote error={new Error(frame.error.message)} />
                ) : (
                  <RecordedPayload
                    session={id}
                    seq={frame.seq}
                    side="output"
                    payload={frame.output}
                    image={before ? inputImage(a, before.seq, before.input) : undefined}
                  />
                )}
                <details>
                  <summary className="text-soft hover:text-ink">Timing and trace</summary>
                  <div className="mt-2">
                    <FrameFacts frame={frame} />
                  </div>
                </details>
              </div>
            ) : (
              <p className="text-soft">This run has no such frame.</p>
            )}
          </Panel>
        ))}
      </div>
    </>
  );
}
