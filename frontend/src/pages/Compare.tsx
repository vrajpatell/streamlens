import { useState } from "react";
import { Bars } from "../components/charts";
import {
  Button,
  Check,
  Empty,
  ErrorNote,
  Field,
  Page,
  Panel,
  Scroll,
  StateLabel,
  linkClass,
} from "../components/ui";
import type { ComparisonReport, ServerInfo } from "../generated/api";
import { api, url } from "../lib/api";
import { ms, number, percent, plural } from "../lib/format";
import { useAction, useJob, useLoad } from "../lib/hooks";
import { useRoute } from "../lib/router";

export function Compare({ info }: { info: ServerInfo }) {
  const { params, setParams } = useRoute();
  const jobId = params.get("job");
  const kinds = [...new Set(info.streams.map((s) => s.output))];
  const [output, setOutput] = useState(
    kinds.find((k) => info.streams.filter((s) => s.output === k).length > 1) ?? kinds[0] ?? "",
  );
  const offered = info.streams.filter((s) => s.output === output);
  const [excluded, setExcluded] = useState<Set<string>>(new Set());
  const [baseline, setBaseline] = useState("");
  const [data, setData] = useState("");
  const [frames, setFrames] = useState(300);
  const [trials, setTrials] = useState(3);
  const sessions = useLoad("compare sessions", (signal) => api.sessions({ limit: 200 }, signal));
  const usable =
    sessions.data?.sessions.filter((s) => s.inputs_recorded && s.output_kind === output) ?? [];
  const action = useAction();
  const job = useJob(jobId);
  const chosen = offered.map((s) => s.name).filter((n) => !excluded.has(n));
  const first = chosen.includes(baseline) ? baseline : (chosen[0] ?? "");
  const running = action.busy || job?.status === "running";

  const start = (): void => {
    void action.run(async () => {
      const started = await api.compareModels({
        streams: [first, ...chosen.filter((n) => n !== first)],
        session_id: data || null,
        synthetic_frames: frames,
        trials,
      });
      setParams({ job: started.id });
    });
  };

  return (
    <Page
      title="Compare"
      intro="Run several streams on the same inputs. Processing happens one stream at a time on this machine."
    >
      <div className="grid gap-3 md:grid-cols-[17rem_minmax(0,1fr)]">
        <Panel title="Setup" className="self-start">
          <form
            className="flex flex-col gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              start();
            }}
          >
            {kinds.length > 1 && (
              <Field label="Output type">
                {(id) => (
                  <select
                    id={id}
                    className="field"
                    value={output}
                    onChange={(e) => {
                      setOutput(e.target.value);
                      setData("");
                    }}
                  >
                    {kinds.map((k) => (
                      <option key={k}>{k}</option>
                    ))}
                  </select>
                )}
              </Field>
            )}
            <fieldset className="flex flex-col gap-1.5">
              <legend className="mb-1 text-soft">Streams</legend>
              {offered.map((s) => (
                <Check
                  key={s.name}
                  label={s.name}
                  checked={!excluded.has(s.name)}
                  onChange={(on) =>
                    setExcluded((old) => {
                      const next = new Set(old);
                      if (on) next.delete(s.name);
                      else next.add(s.name);
                      return next;
                    })
                  }
                />
              ))}
            </fieldset>
            <Field label="Baseline">
              {(id) => (
                <select
                  id={id}
                  className="field"
                  value={first}
                  onChange={(e) => setBaseline(e.target.value)}
                >
                  {chosen.map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              )}
            </Field>
            <Field label="Inputs">
              {(id) => (
                <select
                  id={id}
                  className="field"
                  value={data}
                  onChange={(e) => setData(e.target.value)}
                >
                  <option value="">Generated</option>
                  {usable.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name}
                    </option>
                  ))}
                </select>
              )}
            </Field>
            {!data && (
              <NumberField
                label="Number of inputs"
                value={frames}
                max={5000}
                onChange={setFrames}
              />
            )}
            <NumberField
              label="Trials"
              hint="More trials make the timing more reliable."
              value={trials}
              max={10}
              onChange={setTrials}
            />
            <Button
              type="submit"
              kind="primary"
              disabled={running || chosen.length === 0 || info.read_only}
            >
              {running ? "Running…" : "Compare"}
            </Button>
            {running && jobId && (
              <Button onClick={() => void action.run(() => api.cancelJob(jobId))}>Cancel</Button>
            )}
            <ErrorNote error={action.error} />
          </form>
        </Panel>
        <div className="flex min-w-0 flex-col gap-3">
          <ErrorNote error={job?.error ? new Error(job.error.message) : undefined} />
          {job?.status === "succeeded" ? (
            <Result report={job.result as ComparisonReport} jobId={job.id} />
          ) : (
            <Panel>
              <Empty>
                {running ? "Measuring…" : "Choose streams and inputs, then press Compare."}
              </Empty>
            </Panel>
          )}
        </div>
      </div>
    </Page>
  );
}

function NumberField({
  label,
  hint,
  value,
  max,
  onChange,
}: {
  label: string;
  hint?: string;
  value: number;
  max: number;
  onChange: (value: number) => void;
}) {
  return (
    <Field label={label} hint={hint}>
      {(id) => (
        <input
          id={id}
          type="number"
          min={1}
          max={max}
          required
          className="field num"
          value={Number.isNaN(value) ? "" : value}
          onChange={(e) => onChange(e.target.valueAsNumber)}
        />
      )}
    </Field>
  );
}

export function Result({ report, jobId }: { report: ComparisonReport; jobId: string }) {
  const models = Object.values(report.models);
  const labelled = models.some((m) => m.accuracy !== null);
  const color = (name: string): string =>
    name === report.baseline ? "var(--baseline)" : "var(--candidate)";
  return (
    <>
      <Panel
        flush
        title={`${plural(report.inputs, "input")}, ${plural(report.trials, "trial")}`}
        actions={
          <a className={linkClass} href={url(`/jobs/${jobId}/report.md`)}>
            Download report
          </a>
        }
      >
        <Scroll label="Measurements per stream">
          <table className="grid-table">
            <caption className="sr-only">Measurements per stream</caption>
            <thead>
              <tr>
                <th>Stream</th>
                <th>Against baseline</th>
                <th className="right">p50</th>
                <th className="right">p95</th>
                <th className="right">p99</th>
                <th className="right">Per second</th>
                <th className="right">Errors</th>
                {labelled && <th className="right">Accuracy</th>}
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.name}>
                  <td className="font-medium">{m.name}</td>
                  <td>
                    {m.name === report.baseline ? (
                      <span className="text-faint">baseline</span>
                    ) : (
                      <StateLabel value={report.regressions[m.name]?.verdict ?? "pending"} />
                    )}
                  </td>
                  <td className="num right">{ms(m.latency?.p50)}</td>
                  <td className="num right">{ms(m.latency?.p95)}</td>
                  <td className="num right">{ms(m.latency?.p99)}</td>
                  <td className="num right">{number(m.throughput)}</td>
                  <td className="num right">{number(m.errors)}</td>
                  {labelled && (
                    <td className="num right" title={`${number(m.labelled)} labelled results`}>
                      {percent(m.accuracy)}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
      </Panel>
      {!labelled && (
        <p className="text-soft">
          These inputs have no known labels, so accuracy cannot be computed. Differences below are
          relative to the baseline.
        </p>
      )}
      <div className="grid gap-3 xl:grid-cols-2">
        <Panel title="Processing time, p95">
          <Bars
            label="Processing time, 95th percentile"
            format={(v) => ms(v)}
            items={models.map((m) => ({
              key: m.name,
              name: m.name,
              value: m.latency?.p95 ?? null,
              color: color(m.name),
            }))}
          />
        </Panel>
        <Panel title="Results per second">
          <Bars
            label="Results per second"
            format={(v) => number(v)}
            items={models.map((m) => ({
              key: m.name,
              name: m.name,
              value: m.throughput,
              color: color(m.name),
            }))}
          />
        </Panel>
      </div>
      {Object.values(report.regressions).map((r) => (
        <Panel
          key={r.candidate}
          title={
            <span className="flex flex-wrap items-center gap-x-2">
              {r.candidate}: <StateLabel value={r.verdict} />
            </span>
          }
        >
          {r.reasons.length === 0 ? (
            <p>All {number(r.compared)} compared outputs match within tolerance.</p>
          ) : (
            <ul className="list-disc pl-5">
              {r.reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          )}
        </Panel>
      ))}
    </>
  );
}
