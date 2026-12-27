# Build a web client

`@streamlens/client` connects a browser or Node.js application to a StreamLens server. It has no
dependencies and is not on npm yet, so pack it from a checkout:

```bash
npm ci && npm run build -w @streamlens/client
npm pack -w @streamlens/client
npm install ./streamlens-client-0.1.0-alpha.1.tgz   # in your project
```

```ts
import { StreamLens } from "@streamlens/client";

const client = new StreamLens({ url: "http://localhost:7860" });
const session = await client.connect({ stream: "shapes-baseline" });

session.on("prediction", (event) => {
  console.log(event.seq, event.payload, event.timing.total_ms);
});
session.on("latency", ({ roundTripMs }) => console.log(roundTripMs));

const media = await navigator.mediaDevices.getUserMedia({ video: true });
const video = document.createElement("video");
video.srcObject = media;
await video.play();
const canvas = document.createElement("canvas");
canvas.width = 640;
canvas.height = 480;

setInterval(() => {
  canvas.getContext("2d")?.drawImage(video, 0, 0, 640, 480);
  canvas.toBlob((blob) => blob && session.sendImage(blob), "image/jpeg", 0.8);
}, 100);
```

A page served from another address must be allowed by the server:

```bash
STREAMLENS_ALLOWED_ORIGINS=http://localhost:5173 streamlens run app.py
```

[The package README](https://github.com/vrajpatell/streamlens/blob/main/packages/typescript-client/README.md)
describes reconnection, cancellation, and error handling. The types and the runtime checks are
generated from the server's Python models; see the [protocol reference](../reference/protocol.md).
