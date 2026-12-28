import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../src/App";
import { LineChart } from "../src/components/charts";
import { FrameStrip } from "../src/components/timeline";
import { Value } from "../src/components/payload";
import type { ComparisonReport, Job, ModelResult } from "../src/generated/api";
import { api } from "../src/lib/api";
import { useJob, useLoad } from "../src/lib/hooks";
import { Result } from "../src/pages/Compare";

const format = (v: number | null): string => (v === null ? "none" : `${v} ms`);

describe("LineChart", () => {
  const series = [
    { name: "Baseline", color: "blue", points: [0, 1, 2].map((x) => ({ x, y: x + 1 })) },
    {
      name: "Replay",
      color: "orange",
      points: [0, 1, 2].map((x) => ({ x, y: x === 1 ? null : 9 })),
    },
  ];

  it("reads out every series with the keyboard and selects a frame", async () => {
    const select = vi.fn();
    render(
      <LineChart label="Latency" series={series} format={format} selected={0} onSelect={select} />,
    );
    screen.getByRole("img", { name: "Latency" }).focus();
    await userEvent.keyboard("{ArrowRight}");
    const readout = screen.getByRole("status");
    expect(readout).toHaveTextContent("Frame 1");
    expect(readout).toHaveTextContent("2 msBaseline");
    expect(readout).toHaveTextContent("noneReplay");
    await userEvent.keyboard("{Enter}");
    expect(select).toHaveBeenCalledWith(1);
  });

  it("offers the values as a table", () => {
    render(<LineChart label="Latency" series={series} format={format} />);
    const details = screen.getByText("Show values").closest("details");
    if (!details) throw new Error("no table");
    details.open = true;
    fireEvent(details, new Event("toggle"));
    expect(within(details).getAllByRole("row")).toHaveLength(4);
  });

  it("explains missing data", () => {
    render(<LineChart label="Latency" series={[]} format={format} />);
    expect(screen.getByText("No measurements yet.")).toBeInTheDocument();
  });
});

it("scrubs frames with a native slider", () => {
  const onIndex = vi.fn();
  render(
    <FrameStrip
      lanes={[{ name: "Replay", marks: ["same", "diverged", "failed"] }]}
      seqs={[5, 6, 7]}
      index={1}
      onIndex={onIndex}
    />,
  );
  expect(screen.getByRole("img")).toHaveAccessibleName("Replay: 2 of 3 frames marked");
  const slider = screen.getByRole("slider", { name: "Frame" });
  expect(slider).toHaveAttribute("aria-valuetext", "Frame 6");
  fireEvent.change(slider, { target: { value: "2" } });
  expect(onIndex).toHaveBeenCalledWith(2);
});

it("shows values as text, never as markup", () => {
  render(<Value value={"<img src=x onerror=alert(1)>"} />);
  expect(screen.getByText("<img src=x onerror=alert(1)>")).toBeInTheDocument();
  expect(document.querySelector("img")).toBeNull();
});

it("ignores answers that arrive after the key changed", async () => {
  const waiting = new Map<string, (value: string) => void>();
  function Probe({ name }: { name: string }) {
    const { data } = useLoad(name, () => new Promise<string>((done) => waiting.set(name, done)));
    return <output>{data ?? "loading"}</output>;
  }
  const view = render(<Probe name="a" />);
  view.rerender(<Probe name="b" />);
  await act(() => {
    waiting.get("b")?.("B");
    waiting.get("a")?.("A");
    return Promise.resolve();
  });
  expect(screen.getByRole("status")).toHaveTextContent("B");
});

describe("comparison results", () => {
  const summary = { count: 1, mean: 1, median: 1, std: 0, min: 1, max: 1, p50: 1, p90: 1, p95: 1, p99: 1 }; // prettier-ignore
  const model = (name: string, accuracy: number | null): ModelResult => ({
    name, frames: 1, errors: 0, latency: summary, throughput: 5, accuracy, labelled: accuracy === null ? 0 : 1,
    resources: { cpu_percent: null, memory_mb: null, peak_memory_mb: null, gpu_memory_mb: null },
  }); // prettier-ignore
  const report = (accuracy: number | null): ComparisonReport => ({
    created_at: "", baseline: "a", inputs: 1, warmup: 0, trials: 1, environment: {}, regressions: {},
    models: { a: model("a", accuracy), b: model("b", accuracy) },
  }); // prettier-ignore

  it("shows accuracy only for labelled inputs", () => {
    const view = render(<Result report={report(null)} jobId="j" />);
    expect(screen.queryByText("Accuracy")).toBeNull();
    expect(screen.getByText(/no known labels/)).toBeInTheDocument();
    view.rerender(<Result report={report(0.5)} jobId="j" />);
    expect(screen.getByRole("columnheader", { name: "Accuracy" })).toBeInTheDocument();
  });
});

describe("App", () => {
  const info = {
    name: "test", version: "1", protocol_version: "1.0", demo_mode: true, read_only: false,
    max_payload_bytes: 1, streams: [], environment: {},
  }; // prettier-ignore
  const serve = (respond: (path: string) => Response) =>
    vi.stubGlobal("fetch", vi.fn((address: string) => Promise.resolve(respond(new URL(address).pathname)))); // prettier-ignore

  it("navigates with the keyboard and labels demo data", async () => {
    serve((path) =>
      Response.json(
        path === "/api/info" ? info : path === "/api/logs" ? [] : { total: 0, sessions: [] },
      ),
    );
    render(<App />);
    expect(await screen.findByText("Demo mode.")).toBeInTheDocument();
    expect(screen.getByText(/This server has no streams/)).toBeInTheDocument();
    await userEvent.keyboard("2");
    expect(await screen.findByText(/Nothing recorded yet/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Sessions" })).toHaveAttribute("aria-current", "page");
    await userEvent.type(screen.getByRole("searchbox"), "6");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Sessions");
  });

  it("explains a missing token", async () => {
    serve(() => Response.json({ error: { code: "unauthorized", message: "no" } }, { status: 401 }));
    render(<App />);
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent("needs an access token"),
    );
  });
});

describe("useJob", () => {
  it("polls until the job ends and reports that once", async () => {
    vi.useFakeTimers();
    const job = { id: "j-1", kind: "replay", created_at: "", done: 0 } as const;
    const request = vi
      .spyOn(api, "job")
      .mockResolvedValueOnce({ ...job, status: "running" } as Job)
      .mockResolvedValue({ ...job, status: "succeeded" } as Job);
    const done = vi.fn<(status: string) => void>();
    const Watch = ({ label }: { label: string }) => (
      <p>
        {label} {useJob("j-1", (finished) => done(finished.status))?.status}
      </p>
    );
    try {
      const { rerender } = render(<Watch label="a" />);
      await act(() => vi.advanceTimersByTimeAsync(10));
      expect(screen.getByText("a running")).toBeVisible();
      expect(done).not.toHaveBeenCalled();
      await act(() => vi.advanceTimersByTimeAsync(2000));
      rerender(<Watch label="b" />);
      await act(() => vi.advanceTimersByTimeAsync(2000));
      expect(screen.getByText("b succeeded")).toBeVisible();
      expect(done.mock.calls).toEqual([["succeeded"]]);
      expect(request).toHaveBeenCalledTimes(2);
    } finally {
      request.mockRestore();
      vi.useRealTimers();
    }
  });
});
