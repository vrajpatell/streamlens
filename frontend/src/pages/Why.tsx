import { useState } from "react";
import { LineChart } from "../components/charts";
import { Button, ErrorNote, Facts, Panel, Status, linkClass, type Tone } from "../components/ui";
import type {
  Experiment,
  Factor,
  Investigation,
  ServerInfo,
  SessionRecord,
  Suspicion,
} from "../generated/api";
import { api, url } from "../lib/api";
import { number } from "../lib/format";
import { useAction, useJob, useLoad } from "../lib/hooks";

const TONES: Record<Experiment["outcome"], Tone> = {
  supported: "good",
  "partly supported": "warn",
  "not supported": "bad",
  inconclusive: "warn",
};

/** Possible reasons for a difference, with the measurements behind them. */
export function Why({
  info,
  baseline,
  candidate,
  seq,
  onSelect,
}: {
  info: ServerInfo;
  baseline: SessionRecord;
  candidate: SessionRecord;
  seq: number;
  onSelect: (seq: number) => void;
}) {
  const { data, error, reload } = useLoad(`why ${baseline.id} ${candidate.id}`, (signal) =>
    api.investigate(baseline.id, candidate.id, signal),
  );
  const [jobId, setJobId] = useState<string | null>(null);
  const action = useAction();
  const job = useJob(jobId);
  const tested = job?.status === "succeeded" ? (job.result as Investigation) : undefined;
  const report = tested ?? data;
  const running = action.busy || job?.status === "running";
  const canTest =
    !info.read_only &&
    info.streams.some((s) => s.name === candidate.stream) &&
    report?.suspicions.some((s) => s.testable);
  const failure = action.error ?? (job?.error ? new Error(job.error.message) : undefined);

  return (
    <Panel
      title="Possible causes"
      actions={
        <>
          {canTest && !tested && (
            <Button
              disabled={running}
              title={`Correct the suspected property and run ${candidate.stream} again`}
              onClick={() =>
                void action.run(async () =>
                  setJobId((await api.testCauses(baseline.id, candidate.id)).id),
                )
              }
            >
              {running ? "Testing…" : "Test causes"}
            </Button>
          )}
          <a
            className={linkClass}
            href={
              tested && jobId
                ? url(`/jobs/${encodeURIComponent(jobId)}/report.md`)
                : url("/investigate/report.md", {
                    baseline: baseline.id,
                    candidate: candidate.id,
                  })
            }
          >
            Download investigation
          </a>
        </>
      }
    >
      <ErrorNote error={error} onRetry={reload} />
      <ErrorNote error={failure} />
      {report ? (
        <Findings report={report} seq={seq} onSelect={onSelect} />
      ) : (
        !error && <p className="text-soft">Measuring the frames…</p>
      )}
    </Panel>
  );
}

export function Findings({
  report,
  seq,
  onSelect,
}: {
  report: Investigation;
  seq: number;
  onSelect: (seq: number) => void;
}) {
  // The chart starts at zero, so it cannot show decibels and other negative values.
  const shown = report.suspicions
    .map((s) => report.factors.find((f) => f.name === s.factor))
    .find((f) => f?.points.every(([, value]) => value >= 0));
  return (
    <div className="flex flex-col gap-3">
      <div className={shown ? "grid gap-4 lg:grid-cols-2" : ""}>
        {report.suspicions.length > 0 ? (
          <ol className="flex flex-col gap-4">
            {report.suspicions.map((s) => (
              <Cause key={s.title} suspicion={s} />
            ))}
          </ol>
        ) : (
          <p className="max-w-[75ch]">{report.limits.at(-1) ?? "No cause was found."}</p>
        )}
        {shown && <FactorChart factor={shown} seq={seq} onSelect={onSelect} />}
      </div>
      <details>
        <summary className="w-fit text-soft hover:text-ink">What was measured</summary>
        <Evidence report={report} />
      </details>
    </div>
  );
}

function Cause({ suspicion }: { suspicion: Suspicion }) {
  const { experiment } = suspicion;
  return (
    <li className="flex max-w-[75ch] flex-col gap-1">
      <h3 className="font-semibold">{suspicion.title}</h3>
      <Status tone={experiment ? TONES[experiment.outcome] : "neutral"}>
        {experiment ? `Test: ${experiment.outcome}` : "Suspicion, not tested"}
      </Status>
      <p>{suspicion.basis}</p>
      {experiment && <p>{experiment.summary}</p>}
      <p className="text-soft">Next: {suspicion.next_step}</p>
    </li>
  );
}

function FactorChart({
  factor,
  seq,
  onSelect,
}: {
  factor: Factor;
  seq: number;
  onSelect: (seq: number) => void;
}) {
  const side = (changed: boolean) =>
    factor.points.map(([x, y, c]) => ({ x, y: c === changed ? y : null }));
  const name = factor.name.charAt(0).toUpperCase() + factor.name.slice(1);
  return (
    <div className="min-w-0">
      <h3 className="mb-1 font-semibold">{name} of the input</h3>
      <LineChart
        label={`${name} per frame, for unchanged and changed frames`}
        series={[
          { name: "Unchanged frames", color: "var(--faint)", points: side(false) },
          { name: "Changed frames", color: "var(--accent)", points: side(true) },
        ]}
        format={(value) =>
          value === null
            ? "–"
            : `${number(value, value < 10 ? 2 : value < 100 ? 1 : 0)}${factor.unit}`
        }
        selected={seq}
        onSelect={onSelect}
      />
    </div>
  );
}

function Evidence({ report }: { report: Investigation }) {
  const text = (value: unknown): string =>
    value === null ? "–" : typeof value === "string" ? value : JSON.stringify(value);
  const groups: [string, [string, string][]][] = [
    [
      "What changed",
      report.patterns.map((p) => [p.change, `${number(p.frames)}, first at ${number(p.first)}`]),
    ],
    [
      "By baseline answer",
      report.classes.map((c) => [c.label, `${number(c.changed)} of ${number(c.total)} changed`]),
    ],
    [
      "Median time, ms",
      report.stages.map((s) => [
        s.stage,
        `${s.baseline_ms.toFixed(2)} → ${s.candidate_ms.toFixed(2)}`,
      ]),
    ],
    [
      "Settings that differ",
      report.settings.map((s) => [s.name, `${text(s.baseline)} → ${text(s.candidate)}`]),
    ],
  ];
  return (
    <div className="mt-2 flex flex-col gap-3">
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {groups.map(
          ([title, items]) =>
            items.length > 0 && (
              <div key={title} className="min-w-0">
                <h3 className="mb-1 font-semibold">{title}</h3>
                <Facts items={items} />
              </div>
            ),
        )}
      </div>
      {report.limits.length > 0 && (
        <ul className="list-disc pl-5 text-soft">
          {report.limits.map((limit) => (
            <li key={limit}>{limit}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
