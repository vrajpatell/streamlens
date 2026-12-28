/** Runs the client against the real Python server. */
import { spawn, type ChildProcess } from "node:child_process";
import { existsSync } from "node:fs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, expect, it } from "vitest";
import { ServerError, StreamLens, type InputPreview, type Prediction } from "../src/index.js";

const root = fileURLToPath(new URL("../../../", import.meta.url));
const venv = `${root}.venv/${process.platform === "win32" ? "Scripts/python.exe" : "bin/python"}`;
const python = process.env["STREAMLENS_PYTHON"] ?? (existsSync(venv) ? venv : "python");

let server: ChildProcess;
let client: StreamLens;

beforeAll(async () => {
  server = spawn(python, [`${root}tests/contract_server.py`], {
    stdio: ["pipe", "pipe", "inherit"],
  });
  const url = await new Promise<string>((resolve, reject) => {
    if (server.stdout) createInterface(server.stdout).once("line", resolve);
    server.once("exit", (code) => reject(new Error(`the server exited with ${code}`)));
  });
  client = new StreamLens({ url, token: "contract", reconnectDelayMs: 20 });
}, 30_000);

afterAll(() => server.stdin?.end()); // the server stops when its input closes

it("lists streams and rejects a wrong token", async () => {
  expect((await client.streams()).map((s) => s.name)).toContain("echo");
  const stranger = new StreamLens({ url: client.options.url, token: "wrong" });
  await expect(stranger.streams()).rejects.toMatchObject({ code: "unauthorized" });
  await expect(client.connect()).rejects.toMatchObject({ code: "stream_required" });
});

it("exchanges JSON and streams text", async () => {
  const echo = await client.connect({ stream: "echo" });
  expect((await echo.predict({ a: [1, null, "é"] })).payload).toEqual({ a: [1, null, "é"] });
  await echo.close();

  const words = await client.connect({ stream: "word-stream" });
  const parts: unknown[] = [];
  const result = await words.predict("hello", { onPartial: (p) => parts.push(p.payload) });
  expect(parts.join("")).toBe(result.payload);
  expect(result.chunks).toBe(parts.length);
  await words.close();
});

it("settles predictions that the server samples out or cannot read", async () => {
  const session = await client.connect({ stream: "every_other" });
  expect((await session.predict("a")).payload).toBe("a");
  await expect(session.predict("b")).rejects.toMatchObject({
    code: "dropped",
    message: "Input was dropped: sampled_out.",
  });
  const huge = "x".repeat(9 * 1024 * 1024);
  await expect(session.predict(huge)).rejects.toMatchObject({ code: "payload_too_large", seq: 2 });
  await session.close();
});

it("cancels a running prediction", async () => {
  const session = await client.connect({ stream: "word-stream" });
  const controller = new AbortController();
  const prediction = session.predict("x", {
    signal: controller.signal,
    onPartial: () => controller.abort(),
  });
  await expect(prediction).rejects.toMatchObject({ name: "AbortError" });
  expect((await session.predict("y")).status).toBe("ok");
  await session.close();
});

it("receives media, metrics, and round trips from a server-side source", async () => {
  const session = await client.connect({
    stream: "shapes-baseline",
    source: { type: "synthetic", options: { frames: 30 }, realtime: true },
    options: { backpressure: "block" },
  });
  const inputs: InputPreview[] = [];
  const predictions: Prediction[] = [];
  let metrics = 0;
  let latency = 0;
  session.on("input", (e) => inputs.push(e));
  session.on("prediction", (e) => predictions.push(e));
  session.on("metrics", () => metrics++);
  session.on("latency", (e) => (latency = e.roundTripMs));
  const reason = await new Promise((resolve) =>
    session.on("closed", ({ ended }) => resolve(ended?.reason)),
  );
  expect(reason).toBe("source_finished");
  expect(predictions).toHaveLength(30);
  expect(inputs[0]?.media?.type).toBe("image/jpeg");
  expect([...(predictions[0]?.media?.data.subarray(0, 2) ?? [])]).toEqual([0xff, 0xd8]);
  expect(metrics).toBeGreaterThan(0);
  expect(latency).toBeGreaterThan(0);
});

it("sends images and audio", async () => {
  const pixel =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
  const session = await client.connect({ stream: "size" });
  const result = new Promise<Prediction>((resolve) => session.on("prediction", resolve));
  await session.sendImage(new Blob([Buffer.from(pixel, "base64")], { type: "image/png" }));
  expect((await result).payload).toEqual([1, 1, 3]);
  await session.close();

  const audio = await client.connect({ stream: "peak" });
  const peak = new Promise<Prediction>((resolve) => audio.on("prediction", resolve));
  audio.sendAudio(new Float32Array([0, 0.5, -0.25]), 16_000);
  expect((await peak).payload).toBeCloseTo(0.5, 3);
  await audio.close();
});

it("survives a lost connection without losing inputs or results", async () => {
  const sockets: WebSocket[] = [];
  class Recording extends WebSocket {
    constructor(url: string | URL) {
      super(url);
      sockets.push(this);
    }
  }
  const { url, token } = client.options;
  const unstable = new StreamLens({
    url,
    token: token ?? "",
    reconnectDelayMs: 10,
    WebSocket: Recording,
  });
  const session = await unstable.connect({
    stream: "echo",
    options: { backpressure: "block" },
  });
  const seen: number[] = [];
  session.on("prediction", (e) => seen.push(e.payload as number));
  for (let i = 0; i < 60; i++) {
    session.send(i);
    if (i % 20 === 10) sockets.at(-1)?.close();
    await new Promise((resolve) => setTimeout(resolve, 3));
  }
  await expect.poll(() => seen.length, { timeout: 5000 }).toBe(60);
  expect(seen).toEqual(Array.from({ length: 60 }, (_, i) => i));
  expect(sockets.length).toBeGreaterThan(3);
  await session.close();
});

it("surfaces processor failures", async () => {
  const session = await client.connect({ stream: "fail" });
  const failure = await session.predict(1).catch((error: unknown) => error);
  expect(failure).toBeInstanceOf(ServerError);
  expect(failure).toMatchObject({ exception: "ValueError", message: "no" });
  await session.close();
});
