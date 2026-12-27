// Start a server first: streamlens demo
import { StreamLens } from "@streamlens/client";

const url = process.argv[2] ?? "http://127.0.0.1:7860";
const client = new StreamLens({ url });

// Text, token by token.
const chat = await client.connect({ stream: "word-stream" });
const answer = await chat.predict("hello from TypeScript", {
  onPartial: (part) => process.stdout.write(String(part.payload)),
});
console.log(`\n${String(answer.chunks)} chunks in ${answer.timing.total_ms.toFixed(0)} ms`);
await chat.close();

// Predictions on frames that the server generates.
const shapes = await client.connect({
  stream: "shapes-baseline",
  source: { type: "synthetic", options: { frames: 60, fps: 30 }, realtime: true },
});
let seen = 0;
shapes.on("prediction", () => (seen += 1));
await new Promise((resolve) => shapes.on("closed", resolve));
console.log(`${String(seen)} predictions`);
