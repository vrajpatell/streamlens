# @streamlens/client

Typed client for [StreamLens](https://github.com/vrajpatell/streamlens) servers. Works in browsers
and in Node.js 22 or later, with no dependencies.

The package is not on npm yet. Install it from a checkout:

```bash
npm install && npm run build -w @streamlens/client
npm pack -w @streamlens/client            # creates streamlens-client-0.1.0-alpha.1.tgz
npm install ./streamlens-client-0.1.0-alpha.1.tgz   # in your own project
```

## Use

```ts
import { StreamLens } from "@streamlens/client";

const client = new StreamLens({ url: "http://localhost:7860" });
const session = await client.connect({ stream: "classify" });

session.on("prediction", (event) => console.log(event.seq, event.payload));
session.on("metrics", (metrics) => console.log(metrics.fps, metrics.latency.total?.p95));

canvas.toBlob((blob) => blob && session.sendImage(blob), "image/jpeg", 0.8);

await session.close();
```

Text and JSON streams also offer a request style, with partial results and cancellation:

```ts
const controller = new AbortController();
const result = await session.predict("Tell me a story", {
  onPartial: (part) => output.append(String(part.payload)),
  signal: controller.signal,
});
```

## Behaviour worth knowing

- **Reconnection.** A lost connection is resumed with exponential backoff. The server keeps the
  session for a grace period and repeats missed events; the client repeats inputs the server never
  received. Results are delivered once and in order.
- **Backpressure.** Inputs wait in a bounded queue (`maxPendingInputs`) when the network is slower
  than the producer. The oldest is discarded first and reported as a `dropped` event.
- **Errors.** Every error extends `StreamLensError` and has a stable `code`. `connect()` and
  `predict()` reject; everything else arrives as an `error` or `closed` event.
- **Validation.** Every server message is checked against the schema generated from the Python
  models. Unknown extra fields are accepted.
- **Slow connections.** `await session.ping()` resolves once the server has received every input
  sent before. Limit how many inputs wait for it to keep live results current.
- **Latency.** `latency` events are round trips measured on one clock. The package does not report
  one-way network latency because browser and server clocks are not synchronized.

See the [protocol reference](https://github.com/vrajpatell/streamlens/blob/main/docs/reference/protocol.md)
for the message format.
