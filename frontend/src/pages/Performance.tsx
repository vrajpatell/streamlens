import { useMemo } from "react";
import { Bars, LineChart } from "../components/charts";
import { Empty, ErrorNote, Facts, Field, Page, Panel, Readouts, Scroll } from "../components/ui";
import type { BenchmarkResult, MetricsSnapshot, Summary } from "../generated/api";
import { api } from "../lib/api";
import { dateTime, ms, number, percent, plural, text } from "../lib/format";
import { useLoad } from "../lib/hooks";
import { useRoute } from "../lib/router";

const STAGES: Record<string, string> = {
  queue: "Queue wait",
  preprocess: "Preprocessing",
  inference: "Inference",
  postprocess: "Postprocessing",
  serialization: "Encoding for the client",
  first_output: "First output",
  processing: "Processing without queue",
  total: "Total on the server",
};

export function Performance() {
  const { params, setParams } = useRoute();
  const live = useLoad("live", api.live, 1000);
  const sessions = useLoad("performance sessions", (signal) =>
    api.sessions({ limit: 200 }, signal),
  );
  const benchmarks = useLoad("benchmarks", api.benchmarks);
  const running = live.data?.sessions ?? [];
  const stored = sessions.data?.sessions ?? [];
  const wanted = params.get("session") ?? running[0]?.session_id ?? stored[0]?.id ?? "";
  const active = running.find((s) => s.session_id === wanted);
  const record = stored.find((s) => s.id === wanted);
  const metrics = active?.metrics ?? record?.metrics ?? null;
  const resources = live.data?.resources;

  return (
    <Page
      title="Performance"
      intro="Where the time goes. All durations are measured on the server with a monotonic clock."
    >
      <ErrorNote error={live.error ?? sessions.error} onRetry={sessions.reload} />
      <Readouts
        items={[
          {
            name: "Live sessions",
            value: live.data ? `${live.data.active} / ${live.data.capacity}` : "–",
          },
          {
            name: "Process CPU",
            value: percent(resources?.cpu_percent == null ? null : resources.cpu_percent / 100, 0),
          },
          { name: "Process memory", value: megabytes(resources?.memory_mb) },
          { name: "Peak memory", value: megabytes(resources?.peak_memory_mb) },
          ...(resources?.gpu_memory_mb != null
            ? [{ name: "GPU memory", value: megabytes(resources.gpu_memory_mb) }]
            : []),
        ]}
      />
      <div className="max-w-md">
        <Field label="Session">
          {(id) => (
            <select
              id={id}
              className="field"
              value={wanted}
              onChange={(e) => setParams({ session: e.target.value })}
            >
              {!wanted && <option value="">No sessions yet</option>}
              {running.length > 0 && (
                <optgroup label="Running now">
                  {running.map((s) => (
                    <option key={s.session_id} value={s.session_id}>
                      {s.stream} ({s.session_id.slice(0, 8)})
                    </option>
                  ))}
                </optgroup>
              )}
              <optgroup label="Recorded">
                {stored
                  .filter((s) => !running.some((r) => r.session_id === s.id))
                  .map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name}
                    </option>
                  ))}
              </optgroup>
            </select>
          )}
        </Field>
      </div>
      {metrics ? (
        <Profile metrics={metrics} />
      ) : (
        <Panel>
          <Empty>
            {sessions.loading ? "Loading…" : "Start a stream or record a session to profile it."}
          </Empty>
        </Panel>
      )}
      {record && !active && <Frames id={record.id} />}
      <Benchmarks results={benchmarks.data} error={benchmarks.error} />
    </Page>
  );
}

const megabytes = (value: number | null | undefined): string =>
  value === null || value === undefined ? "–" : `${number(value)} MB`;

export function Profile({ metrics }: { metrics: MetricsSnapshot }) {
  const { latency, counters } = metrics;
  const known = Object.keys(STAGES).filter((k) => latency[k]);
  const custom = Object.keys(latency).filter((k) => !(k in STAGES));
  const parts = ["queue", "preprocess", "inference", "postprocess", "serialization", ...custom];
  return (
    <>
      <Readouts
        items={[
          { name: "Results per second", value: number(metrics.throughput, 1) },
          { name: "Completed", value: number(counters.completed) },
          { name: "Dropped", value: percent(metrics.dropped_ratio) },
          { name: "Errors", value: percent(metrics.error_rate) },
          {
            name: "Fullest queue",
            value: `${metrics.queue_high_watermark} / ${metrics.queue_capacity}`,
          },
          ...(metrics.tokens_per_second !== null
            ? [{ name: "Tokens per second", value: number(metrics.tokens_per_second, 1) }]
            : []),
          ...Object.entries(metrics.custom).map(([name, value]) => ({
            name,
            value: number(value, 2),
          })),
        ]}
      />
      <div className="grid gap-3 xl:grid-cols-2">
        <Panel title="Mean time per stage">
          <Bars
            label="Mean time per stage"
            format={(v) => ms(v)}
            items={parts
              .filter((k) => latency[k])
              .map((k) => ({ key: k, name: STAGES[k] ?? k, value: latency[k]?.mean ?? null }))}
          />
        </Panel>
        <Panel title="Percentiles" flush>
          <SummaryTable
            rows={[...known, ...custom].map((k) => [STAGES[k] ?? k, latency[k]] as const)}
          />
        </Panel>
      </div>
    </>
  );
}

function SummaryTable({ rows }: { rows: (readonly [string, Summary | undefined])[] }) {
  return (
    <Scroll label="Percentiles per stage">
      <table className="grid-table">
        <thead>
          <tr>
            <th>Stage</th>
            {["p50", "p90", "p95", "p99", "max"].map((h) => (
              <th key={h} className="right">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, s]) => (
            <tr key={name}>
              <td>{name}</td>
              {[s?.p50, s?.p90, s?.p95, s?.p99, s?.max].map((v, i) => (
                <td key={i} className="num right whitespace-nowrap">
                  {ms(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </Scroll>
  );
}

function Frames({ id }: { id: string }) {
  const { data, error } = useLoad(`performance ${id}`, (signal) => api.timeline(id, signal));
  const [processing, queue] = useMemo(() => {
    const points = data?.points ?? [];
    return [
      points.map((p) => ({ x: p.seq, y: p.ms })),
      points.map((p) => ({ x: p.seq, y: p.queue_ms })),
    ];
  }, [data]);
  if (error) return <ErrorNote error={error} />;
  if (!data) return null;
  return (
    <div className="grid gap-3 xl:grid-cols-2">
      <Panel title="Processing time per frame">
        <LineChart
          label="Processing time per frame"
          series={[{ name: "Processing time", color: "var(--baseline)", points: processing }]}
          format={(v) => ms(v)}
        />
      </Panel>
      <Panel title="Queue wait per frame">
        <LineChart
          label="Queue wait per frame"
          series={[{ name: "Queue wait", color: "var(--baseline)", points: queue }]}
          format={(v) => ms(v)}
        />
      </Panel>
    </div>
  );
}

function Benchmarks({
  results,
  error,
}: {
  results: BenchmarkResult[] | undefined;
  error: Error | undefined;
}) {
  return (
    <Panel title="Benchmark history" flush={Boolean(results?.length)}>
      <ErrorNote error={error} />
      {results?.length === 0 && (
        <p className="text-soft">
          Results of <code className="num">streamlens benchmark</code> are kept here.
        </p>
      )}
      {results && results.length > 0 && (
        <Scroll label="Benchmark history">
          <table className="grid-table">
            <thead>
              <tr>
                <th>Benchmark</th>
                <th className="right">p50</th>
                <th className="right">p95</th>
                <th className="right">Per second</th>
                <th className="right">Spread</th>
                <th>Measured</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r) => (
                <tr key={`${r.name} ${r.created_at}`} className="align-top">
                  <td className="min-w-56">
                    {r.name}
                    <details className="text-xs">
                      <summary className="text-faint hover:text-ink">
                        {plural(r.inputs, "input")}, {plural(r.trials, "trial")}
                      </summary>
                      <div className="py-1">
                        <Facts
                          items={[
                            ["source", r.source],
                            ["input", r.input_shape],
                            ["CPU", text(r.environment["cpu"] ?? "unknown")],
                            ...r.limitations.map((l, i): [string, string] => [`limit ${i + 1}`, l]),
                          ]}
                        />
                      </div>
                    </details>
                  </td>
                  <td className="num right">{ms(r.latency["processing"]?.p50)}</td>
                  <td className="num right">{ms(r.latency["processing"]?.p95)}</td>
                  <td className="num right">{number(r.throughput, 1)}</td>
                  <td className="num right">{percent(r.trial_spread)}</td>
                  <td className="whitespace-nowrap">{dateTime(r.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
      )}
    </Panel>
  );
}
