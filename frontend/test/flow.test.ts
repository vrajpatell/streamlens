import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { decibels, isSilent, samplesOf } from "../src/lib/audio";
import { Flow, narrower, PaceMeter } from "../src/lib/flow";
import { newestShared } from "../src/lib/live";

beforeEach(() => void vi.useFakeTimers({ toFake: ["performance", "setTimeout", "clearTimeout"] }));
afterEach(() => void vi.useRealTimers());

const wait = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/** Offer 15 images per second for `seconds` to a connection that takes `ms` for each of them. */
async function send(flow: Flow, seconds: number, ms: number, roundTrip = 200) {
  let free = performance.now();
  const delays: number[] = [];
  for (let i = 0; i < seconds * 15; i++) {
    if (flow.free) {
      const now = performance.now();
      free = Math.max(free, now) + ms;
      const delay = free - now + roundTrip;
      delays.push(delay);
      void flow.track(wait(delay));
    }
    await vi.advanceTimersByTimeAsync(1000 / 15);
  }
  return delays;
}

describe("Flow", () => {
  it("lets everything through a fast connection", async () => {
    const delays = await send(new Flow(), 10, 5);
    expect(delays.length).toBeGreaterThan(140);
  });

  it("does not let inputs pile up in a slow one, and still uses it", async () => {
    const delays = await send(new Flow(), 30, 500);
    expect(Math.max(...delays)).toBeLessThan(2000);
    expect(delays.length).toBeGreaterThan(40); // of the 60 that fit
  });

  it("follows a connection that gets slower, and one that recovers", async () => {
    const flow = new Flow();
    await send(flow, 5, 5);
    const slow = await send(flow, 30, 500);
    expect(Math.max(...slow.slice(-20))).toBeLessThan(2000);
    const fast = await send(flow, 10, 5);
    expect(fast.length).toBeGreaterThan(120);
  });

  it("forgets inputs of a lost connection", async () => {
    const flow = new Flow();
    await flow.track(Promise.reject(new Error("lost")));
    expect(flow.waiting).toBe(0);
  });
});

it("reports the pace once per period", () => {
  const report = vi.fn();
  const meter = new PaceMeter(report, 1000);
  for (let i = 0; i < 10; i++) {
    vi.advanceTimersByTime(200);
    meter.count(i % 5 === 0);
  }
  expect(report.mock.calls).toEqual([[{ sent: 1, wanted: 5 }], [{ sent: 1, wanted: 5 }]]);
});

it("shrinks images only as far as the connection needs", () => {
  expect(narrower(640, { sent: 29, wanted: 30 })).toBe(640);
  expect(narrower(1280, { sent: 15, wanted: 30 })).toBe(905);
  expect(narrower(640, { sent: 0, wanted: 30 })).toBe(320);
  expect(narrower(200, { sent: 1, wanted: 30 })).toBe(200);
});

it("measures loudness and recognizes a silent microphone", () => {
  expect(decibels(new Float32Array(100).fill(1))).toBe(0);
  expect(decibels(new Float32Array(100).fill(-0.1))).toBeCloseTo(-20);
  expect(decibels(new Float32Array(0))).toBe(-120);
  const data = new Uint8Array([0, 0, 0, 0x40, 0, 0x80]);
  expect([...samplesOf({ type: "audio/pcm", data })]).toEqual([0, 0.5, -1]);
  expect(isSilent(Array<number>(19).fill(-94))).toBe(false); // too early to tell
  expect(isSilent([-20, ...Array<number>(20).fill(-94)])).toBe(true);
  expect(isSilent([...Array<number>(19).fill(-94), -60])).toBe(false);
});

it("finds the newest input that all runs answered", () => {
  const run = (...seqs: number[]) => seqs.map((seq) => ({ seq }));
  expect(newestShared([run(1, 2, 3, 4), run(1, 2, 3)])).toBe(3);
  expect(newestShared([run(5), run(4)])).toBeUndefined();
  expect(newestShared([])).toBeUndefined();
});
