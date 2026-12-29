import { describe, expect, it, vi } from "vitest";
import { columns, scaleMax, ticks } from "../src/components/charts";
import { agreement, answerOf, type LivePoint } from "../src/lib/live";
import { boxOf, isPredictions } from "../src/lib/predictions";
import { ApiError, api, url } from "../src/lib/api";
import { bytes, ms, number, percent, seconds } from "../src/lib/format";
import { link } from "../src/lib/router";
import { divergentIndexes } from "../src/pages/Replay";

describe("charts", () => {
  it("chooses round axis steps that cover the data", () => {
    expect(ticks(3.4)).toEqual([0, 1, 2, 3, 4]);
    expect(ticks(87)).toEqual([0, 50, 100]);
    expect(ticks(0)).toEqual([0, 1]);
  });

  it("keeps the slowest value when frames share a column", () => {
    const points = Array.from({ length: 100 }, (_, x) => ({ x, y: x === 42 ? 99 : 1 }));
    const reduced = columns([{ name: "a", color: "", points }], 10);
    expect(reduced).toHaveLength(10);
    expect(reduced[4]).toEqual({ from: 40, to: 49, values: [99] });
  });

  it("aligns series with different frames and keeps gaps", () => {
    const a = { name: "a", color: "", points: [{ x: 1, y: 5 }, { x: 3, y: null }] }; // prettier-ignore
    const b = { name: "b", color: "", points: [{ x: 2, y: 0 }] };
    expect(columns([a, b], 100).map((c) => [c.from, ...c.values])).toEqual([
      [1, 5, null],
      [2, null, 0],
      [3, null, null],
    ]);
  });

  it("cuts off rare spikes and says how many", () => {
    const usual = Array.from({ length: 99 }, () => 2);
    expect(scaleMax([...usual, 500])).toEqual({ max: 4, clipped: 1 });
    expect(scaleMax([1, 500])).toEqual({ max: 500, clipped: 0 });
    expect(scaleMax([])).toEqual({ max: 1, clipped: 0 });
  });
});

it("maps divergent ranges to positions, also with missing frames", () => {
  expect([...divergentIndexes([0, 2, 3, 7, 9, 12], [[2, 3], [8, 10]])]).toEqual([1, 2, 4]); // prettier-ignore
  expect(divergentIndexes([1, 2], []).size).toBe(0);
});

it("formats measurements", () => {
  expect([ms(0.1234), ms(12.34), ms(1234), ms(12_345), ms(null)]).toEqual([
    "0.12 ms", "12.3 ms", "1234 ms", "12.3 s", "–",
  ]); // prettier-ignore
  expect([bytes(10), bytes(1536), bytes(3 * 1024 ** 3)]).toEqual(["10 B", "1.5 KB", "3.0 GB"]);
  expect([number(1234567), percent(0.1234), seconds(125)]).toEqual(["1,234,567", "12.3%", "2 min 5 s"]); // prettier-ignore
});

it("recognizes predictions", () => {
  expect(isPredictions([{ label: "a", score: 1 }])).toBe(true);
  expect(isPredictions([1])).toBe(false);
  expect(isPredictions({ label: "a" })).toBe(false);
});

it("reads boxes in both notations", () => {
  const box = { xmin: 1, ymin: 2, xmax: 3, ymax: 4 };
  expect(boxOf({ label: "a", box })).toEqual([1, 2, 3, 4]);
  expect(boxOf({ label: "a", box: [1, 2, 3, 4] })).toEqual([1, 2, 3, 4]);
  for (const bad of [undefined, null, [1, 2], { xmin: 1 }, "box"]) {
    expect(boxOf({ label: "a", box: bad })).toBeUndefined();
  }
});

it("compares what two runs answered", () => {
  const at = (label: string, x: number) => ({ label, score: x, box: [x, 0, 9, 9] });
  expect(answerOf([at("dog", 1), at("cat", 2)])).toBe("cat, dog"); // detections: any order
  expect(answerOf([{ label: "cat" }, { label: "dog" }])).toBe("cat"); // a ranking: the first
  expect(answerOf([])).toBeDefined(); // finding nothing is an answer
  expect(answerOf(null)).toBeUndefined();
  expect(answerOf({ a: 1 })).toBe('{"a":1}');
  const points = (answers: Record<number, string | undefined>): LivePoint[] =>
    Object.entries(answers).map(([seq, answer]) => ({
      seq: Number(seq),
      ms: 1,
      status: "ok",
      answer,
    }));
  const first = points({ 1: "cat", 2: "dog", 3: "cat", 4: undefined });
  const second = points({ 2: "dog", 3: "dog", 4: "cat", 5: "cat" });
  expect(agreement(first, second)).toEqual({ same: 1, both: 2 });
});

it("builds links and addresses", () => {
  expect(link("sessions/a", { frame: 3 })).toBe("#/sessions/a?frame=3");
  expect(url("/sessions", { q: "a b", empty: "", none: null, zero: 0 })).toBe(
    "http://localhost:3000/api/sessions?q=a+b&zero=0",
  );
});

describe("api", () => {
  const answer = (status: number, body: unknown) =>
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status })),
    );

  it("reports structured server errors", async () => {
    answer(404, { error: { code: "session_not_found", message: "No session 'x'." } });
    await expect(api.session("x")).rejects.toMatchObject({
      code: "session_not_found",
      message: "No session 'x'.",
      status: 404,
    });
  });

  it("explains an unreachable server", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("failed")));
    await expect(api.info()).rejects.toBeInstanceOf(ApiError);
    await expect(api.info()).rejects.toMatchObject({ code: "offline" });
  });

  it("escapes identifiers", async () => {
    answer(200, []);
    await api.frame("a/b", 3);
    expect(fetch).toHaveBeenCalledWith(
      "http://localhost:3000/api/sessions/a%2Fb/frames?start=3&end=4&limit=1",
      expect.anything(),
    );
  });
});
