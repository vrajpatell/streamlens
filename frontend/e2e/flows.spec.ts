import { readFile } from "node:fs/promises";
import type { Locator, Page } from "@playwright/test";
import { expect, test } from "./test";

const readout = (page: Page, name: string): Locator =>
  page.locator("dl > div").filter({ hasText: name }).locator("dd").first();

test("stream generated frames, pause, resume, and stop", async ({ page }) => {
  await page.goto("/#/playground?stream=shapes-baseline");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByText("Running")).toBeVisible();
  await expect(page.getByRole("list", { name: /Predictions/ })).toContainText(/circle|square/);
  await expect(readout(page, "Results per second")).toHaveText(/^[1-9]/);
  await expect(readout(page, "Round trip")).toHaveText(/ms$/);
  const drawn = await page.getByLabel("Annotated output frame").evaluate((canvas) => {
    const { width, height } = canvas as HTMLCanvasElement;
    return (canvas as HTMLCanvasElement)
      .getContext("2d")
      ?.getImageData(0, 0, width, height)
      .data.some((v, i) => i % 4 < 3 && v > 100);
  });
  expect(drawn).toBe(true);
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.getByText("Paused")).toBeVisible();
  await page.getByRole("button", { name: "Resume" }).click();
  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.getByText("Stopped")).toBeVisible();
});

test("record the camera only with consent, then inspect it", async ({ page }) => {
  await page.goto("/#/playground?stream=shapes-baseline");
  await page.getByLabel("Source").selectOption("Camera");
  await page.getByLabel("Record this session").check();
  await page.getByLabel("Session name").fill("camera without consent");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByLabel("Camera preview")).toBeVisible();
  await expect(page.getByText("Recording results only")).toBeVisible();
  await expect(readout(page, "Results per second")).toHaveText(/^[1-9]/);
  await page.getByRole("button", { name: "Stop" }).click();
  await page.getByRole("link", { name: "Open the recorded session" }).click();
  await expect(page.getByText("Inputs not recorded")).toBeVisible();
  await expect(page.getByText("The input was not recorded.")).toBeVisible();

  await page.goto("/#/playground?stream=shapes-baseline");
  await page.getByLabel("Source").selectOption("Camera");
  await page.getByLabel("Record this session").check();
  await page.getByLabel("Store the raw images").check();
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByText("Recording inputs and results")).toBeVisible();
  await expect(readout(page, "Results per second")).toHaveText(/^[1-9]/);
  await page.getByRole("button", { name: "Stop" }).click();
  await page.getByRole("link", { name: "Open the recorded session" }).click();
  await expect(page.getByRole("img", { name: /input of frame/ })).toBeVisible();
});

/** A second of moving shapes, recorded by the browser itself. */
const recordClip = (page: Page): Promise<number[]> =>
  page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = [320, 240];
    const context = canvas.getContext("2d");
    let x = 60;
    const timer = setInterval(() => {
      if (!context) return;
      context.fillStyle = "#202020";
      context.fillRect(0, 0, 320, 240);
      context.fillStyle = "#e0e0e0";
      context.fillRect(x++, 80, 80, 80);
    }, 20);
    const recorder = new MediaRecorder(canvas.captureStream(25), { mimeType: "video/webm" });
    const parts: Blob[] = [];
    recorder.ondataavailable = (event) => parts.push(event.data);
    const stopped = new Promise((resolve) => (recorder.onstop = resolve));
    recorder.start();
    await new Promise((resolve) => setTimeout(resolve, 1200));
    recorder.stop();
    await stopped;
    clearInterval(timer);
    return [...new Uint8Array(await new Blob(parts).arrayBuffer())];
  });

test("compare two streams side by side on a video file", async ({ page }) => {
  await page.goto("/#/playground?stream=shapes-baseline");
  const clip = Buffer.from(await recordClip(page));
  await page.getByLabel("Source").selectOption("Video file");
  await expect(page.getByRole("button", { name: "Start" })).toBeDisabled();
  await page
    .getByLabel("File", { exact: true })
    .setInputFiles({ name: "clip.webm", mimeType: "video/webm", buffer: clip });
  await page.getByLabel("Compare with").selectOption("shapes-candidate");
  await page.getByLabel("Frames per second").fill("10");
  await page.getByLabel("Record this session").check();
  await page.getByLabel("Store the raw images").check();
  await page.getByLabel("Session name").fill("clip");
  await page.getByRole("button", { name: "Start" }).click();
  // The run ends by itself after the last frame, without losing one.
  await expect(page.getByText("Stopped")).toBeVisible();
  await expect(page.getByRole("heading", { name: "shapes-candidate" })).toBeVisible();
  await expect(page.getByText(/Same labels on (\d+) of the last \1 inputs/)).toBeVisible();
  await expect(page.getByRole("row", { name: /Dropped/ })).toContainText("0.0%");
  await page.getByRole("link", { name: "Compare both recordings frame by frame" }).click();
  await expect(page.getByRole("heading", { name: "Verdict: match" })).toBeVisible();
  await expect(page.getByLabel("Replayed run")).toHaveValue(/./);
  await expect(page.getByRole("img", { name: "Boxes: square" })).toHaveCount(2);
});

test("a file that is no video is refused", async ({ page }) => {
  await page.goto("/#/playground?stream=shapes-baseline");
  await page.getByLabel("Source").selectOption("Video file");
  await page
    .getByLabel("File", { exact: true })
    .setInputFiles({ name: "notes.mp4", mimeType: "video/mp4", buffer: Buffer.from("no video") });
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByText(/This browser cannot read notes\.mp4/)).toBeVisible();
  await expect(page.getByText("Stopped")).toBeVisible();
});

test("feed two streams from one camera", async ({ page }) => {
  await page.goto("/#/playground?stream=shapes-baseline");
  await page.getByLabel("Source").selectOption("Camera");
  await page.getByLabel("Compare with").selectOption("shapes-candidate");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByLabel("Camera preview")).toBeVisible();
  await expect(page.getByText(/of the last [1-9]\d* inputs that both answered/)).toBeVisible();
  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.getByText("Stopped")).toBeVisible();
  // Another choice must not show the results of the stream chosen before.
  await page.getByLabel("Compare with").selectOption("Nothing");
  await expect(page.getByRole("heading", { name: "Side by side" })).toHaveCount(0);
});

test("stream the microphone", async ({ page }) => {
  await page.goto("/#/playground?stream=audio-meter");
  await page.getByLabel("Source").selectOption("Microphone");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByText(/rms_db/)).toBeVisible();
  await expect(readout(page, "Results per second")).toHaveText(/^[5-9]|^1\d/);
  await expect(page.getByRole("img", { name: "Loudness of the latest input" })).toBeVisible();
  await expect(page.getByText("Fake Default Audio Input", { exact: true })).toBeVisible();
  await expect(page.getByText(/delivers only silence/)).toHaveCount(0);
  await page.getByRole("button", { name: "Stop" }).click();

  const choice = page.getByLabel("Microphone");
  await choice.selectOption("Fake Audio Input 1");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.locator("span", { hasText: /^Fake Audio Input 1$/ })).toBeVisible();
  await page.getByRole("button", { name: "Stop" }).click();
});

test("say so when the microphone is silent", async ({ page }) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = () =>
      Promise.resolve(new AudioContext().createMediaStreamDestination().stream);
  });
  await page.goto("/#/playground?stream=audio-meter");
  await page.getByLabel("Source").selectOption("Microphone");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByText(/delivers only silence/)).toBeVisible();
  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.getByText(/delivers only silence/)).toHaveCount(0);
});

test("keep the delay short on a slow connection", async ({ page }) => {
  // Everything the page sends goes through a line that carries 100 kB per second.
  await page.routeWebSocket(/\/ws/, (socket) => {
    const server = socket.connectToServer();
    let line = Promise.resolve();
    socket.onMessage((message) => {
      line = line.then(async () => {
        await new Promise((resolve) => setTimeout(resolve, message.length / 100));
        server.send(message);
      });
    });
  });
  await page.goto("/#/playground?stream=edges");
  await page.getByLabel("Source").selectOption("Camera");
  await page.getByLabel("Frames per second").fill("60");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByText(/Slow connection: about .* of 60 frames per second/)).toBeVisible();
  await page.waitForTimeout(3000); // without a limit, the delay would have grown to seconds
  await expect(readout(page, "Round trip")).toHaveText(/^\d{1,3}(\.\d+)? ms$/);
  await page.getByRole("button", { name: "Stop" }).click();
});

test("feed two streams from one microphone", async ({ page }) => {
  await page.goto("/#/playground?stream=audio-meter");
  await page.getByLabel("Source").selectOption("Microphone");
  await page.getByLabel("Compare with").selectOption("chunk_length");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByText(/of the last [1-9]\d* inputs that both answered/)).toBeVisible();
  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.getByText("Stopped")).toBeVisible();
});

test("play back an audio stream", async ({ page }) => {
  await page.goto("/#/playground?stream=echo_audio");
  await page.getByLabel("Play the output").check();
  await page.getByRole("button", { name: "Start" }).click();
  await expect(page.getByText(/Audio chunk [1-9]/)).toBeVisible();
  await page.getByRole("button", { name: "Stop" }).click();
});

test("text appears token by token and can be cancelled", async ({ page }) => {
  await page.goto("/#/playground?stream=word-stream");
  await page.getByRole("button", { name: "Start" }).click();
  await page.getByLabel("Text", { exact: true }).fill("hello world");
  await page.getByRole("button", { name: "Send" }).click();
  const answer = page.getByRole("listitem").filter({ hasText: "hello world" });
  await expect(answer).toContainText("You sent 2 words");
  await expect(answer).toContainText(/first token [\d.]+ ms · total/);
  await page.getByLabel("Text", { exact: true }).fill("stop me");
  await page.getByRole("button", { name: "Send" }).click();
  await expect(page.getByRole("listitem").filter({ hasText: "stop me" })).toContainText("You sent");
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("listitem").filter({ hasText: "stop me" })).toContainText(
    "cancelled",
  );
});

test("overload is visible, not hidden", async ({ page }) => {
  await page.goto("/#/playground?stream=slow");
  await page.getByLabel("Frames per second").fill("60");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(readout(page, "Dropped")).toHaveText(/^[1-9]\d\.\d%$/);
  await expect(page.getByRole("list", { name: "Events" })).toContainText("Dropped: queue_full");
  await page.getByRole("button", { name: "Stop" }).click();
});

test("processor failures reach the playground and the console", async ({ page }) => {
  await page.goto("/#/playground?stream=reciprocal");
  await page.getByRole("button", { name: "Start" }).click();
  await page.getByLabel("JSON value").fill("0");
  await page.getByRole("button", { name: "Send" }).click();
  await expect(page.getByRole("list", { name: "Events" })).toContainText("division by zero");
  await page.getByRole("link", { name: "Server log" }).click();
  await page.getByLabel("Level").selectOption("error");
  const entry = page.getByRole("listitem").filter({ hasText: "division by zero" });
  await entry.click();
  await expect(entry).toContainText("ZeroDivisionError");
  await expect(entry).toContainText("in reciprocal");
});

test("survives a lost connection", async ({ page }) => {
  let sever = (): Promise<void> => Promise.resolve();
  await page.routeWebSocket(/\/ws/, (route) => {
    route.connectToServer();
    sever = () => route.close({ code: 1012 });
  });
  await page.goto("/#/playground?stream=shapes-baseline");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(readout(page, "Results per second")).toHaveText(/^[1-9]/);
  await sever();
  const events = page.getByRole("list", { name: "Events" });
  await expect(events).toContainText("Connection reconnecting");
  await expect(events).toContainText("Connection open");
  await expect(page.getByText("Running")).toBeVisible();
  await page.getByRole("button", { name: "Stop" }).click();
});

test("find the regression, step through it, and download the report", async ({ page }) => {
  await page.goto("/#/replay");
  await expect(page.getByRole("heading", { name: "Verdict: regression" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Frame 120" })).toBeVisible();
  await expect(page.getByText("disappeared").last()).toBeVisible();
  await expect(page.getByText("Note: The scene gets darker here")).toBeVisible();
  await page.keyboard.press("ArrowLeft");
  await expect(page.getByRole("heading", { name: "Frame 119" })).toBeVisible();
  await expect(page.getByText("Same output")).toBeVisible();
  await page.keyboard.press("n");
  await expect(page.getByRole("heading", { name: "Frame 120" })).toBeVisible();
  await page.keyboard.press("Shift+ArrowRight");
  await expect(page.getByRole("heading", { name: "Frame 130" })).toBeVisible();
  await page.getByRole("button", { name: "Play", exact: true }).click();
  // Playback keeps moving, so wait for any later frame and not for one exact number.
  await expect
    .poll(async () => {
      const title = await page.getByRole("heading", { name: /^Frame \d+/ }).textContent();
      return Number(/\d+/.exec(title ?? "")?.[0]);
    })
    .toBeGreaterThanOrEqual(133);
  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.getByRole("button", { name: "Play", exact: true })).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download report" }).click();
  const report = await readFile(await (await download).path(), "utf8");
  expect(report).toContain("Verdict: regression");
});

test("find and test the cause of a regression", async ({ page }) => {
  await page.goto("/#/replay");
  await expect(page.getByText("The candidate treats dark images differently")).toBeVisible();
  await expect(page.getByText("Suspicion, not tested")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Brightness of the input" })).toBeVisible();
  await page.getByRole("button", { name: "Test causes" }).click();
  await expect(page.getByText("Test: supported")).toBeVisible();
  await expect(page.getByText(/40 of 40 changed frames agree/)).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download investigation" }).click();
  const report = await readFile(await (await download).path(), "utf8");
  expect(report).toContain("Test: supported");
  expect(report).toContain("### Regression test");
});

test("compare only the labels above a score", async ({ page }) => {
  await page.goto("/#/replay");
  await page.getByLabel("What to compare").selectOption("Only labels scored above 0.7");
  await expect(
    page.getByText(/180 of 300 outputs differ.*label 'square' became 'nothing'/),
  ).toBeVisible();
  await expect(page.getByText("The candidate treats dark images differently")).toBeVisible();
  await page.getByRole("button", { name: "Test causes" }).click();
  await expect(page.getByText("Test: supported")).toBeVisible();
  for (const name of ["Download report", "Download investigation"]) {
    const download = page.waitForEvent("download");
    await page.getByRole("link", { name }).click();
    const report = await readFile(await (await download).path(), "utf8");
    expect(report).toContain("Only labels with a score above 0.7 were compared.");
  }
  await page.reload(); // the choice is part of the address
  await expect(page.getByLabel("What to compare")).toHaveValue("0.7");
});

test("replay a session through another stream", async ({ page }) => {
  await page.goto("/#/replay");
  await page.getByLabel("Baseline session").selectOption("demo-regression");
  await page.getByLabel("Replay through").selectOption("shapes-baseline");
  await page.getByRole("button", { name: "Replay", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Verdict: match" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Possible causes" })).toHaveCount(0);
});

test("compare streams on recorded inputs", async ({ page }) => {
  await page.goto("/#/compare");
  await page.getByLabel("Inputs", { exact: true }).selectOption("demo-regression");
  await page.getByLabel("Trials").fill("1");
  await page.getByRole("button", { name: "Compare", exact: true }).click();
  const row = page.getByRole("row", { name: /shapes-candidate/ });
  await expect(row).toContainText("regression");
  await expect(row).toContainText("40.0%");
});

test("export, import, annotate, verify, and delete a session", async ({ page }) => {
  await page.goto("/#/sessions?q=demo-regression&kind=run");
  await page.getByRole("link", { name: "demo-regression", exact: true }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Export" }).click();
  const bundle = await (await download).path();
  await page.goto("/#/sessions");
  await page.getByLabel("Session bundle").setInputFiles({
    name: "copy.slens",
    mimeType: "application/octet-stream",
    buffer: await readFile(bundle),
  });
  await expect(page.getByRole("button", { name: "Verify" })).toBeVisible();
  await page.getByRole("button", { name: "Verify" }).click();
  await expect(page.getByText("Every stored payload matches its checksum.")).toBeVisible();
  await page.getByLabel(/Add a note/).fill("checked by hand");
  await page.getByRole("button", { name: "Add note" }).click();
  await expect(page.getByRole("listitem").filter({ hasText: "checked by hand" })).toBeVisible();
  await page.getByRole("button", { name: "Delete" }).click();
  await page.getByRole("button", { name: "Delete permanently" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Sessions" })).toBeVisible();
});

test.describe("damaged uploads", () => {
  test.use({ allowed: ["status of 409"] });
  test("are refused with an explanation", async ({ page }) => {
    await page.goto("/#/sessions");
    await page
      .getByLabel("Session bundle")
      .setInputFiles({ name: "bad.slens", mimeType: "application/zip", buffer: Buffer.from("x") });
    await expect(page.getByRole("alert")).toContainText(/bundle/i);
  });
});

test("long runs keep memory bounded", async ({ page }) => {
  await page.goto("/#/playground?stream=shapes-baseline");
  await page.getByLabel("Frames per second").fill("60");
  await page.getByRole("button", { name: "Start" }).click();
  await expect(readout(page, "Results per second")).toHaveText(/^[1-9]/);
  const client = await page.context().newCDPSession(page);
  const heap = async (): Promise<number> => {
    await client.send("HeapProfiler.collectGarbage");
    return (await client.send("Runtime.getHeapUsage")).usedSize;
  };
  await page.waitForTimeout(5000);
  const before = await heap();
  await page.waitForTimeout(8000);
  expect((await heap()) - before).toBeLessThan(4 * 1024 * 1024);
  await page.getByRole("button", { name: "Stop" }).click();
});
