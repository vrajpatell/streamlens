# Deployment

StreamLens is built for a developer's own machine. It can also serve a team or a public demo; this
page lists what changes.

## Beyond localhost

By default the server accepts connections from this machine only, checks the `Host` and `Origin`
headers, and needs no login. Listening on another interface must be requested:

```bash
streamlens run app.py --host 0.0.0.0 --allow-public
```

This generates an access token and prints a URL containing it. Set your own with
`STREAMLENS_AUTH_TOKEN`. Anyone with the token can run your streams and read and delete
recordings.

**Use TLS.** Browsers allow camera and microphone access only on `localhost` or HTTPS, and the
token must not travel in the clear. Put a reverse proxy in front:

```nginx
location / {
    proxy_pass http://127.0.0.1:7860;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_read_timeout 1h;
    client_max_body_size 64m;
}
```

With a proxy on the same machine keep `--host 127.0.0.1` and allow the public name:

```toml
[server]
allowed_hosts = ["lens.example.com"]
auth_token = "a long random value"
```

A server bound to localhost generates no token of its own, so set one as above.

## Public demos

```bash
STREAMLENS_READ_ONLY=true STREAMLENS_PUBLIC_WITHOUT_AUTH=true \
  streamlens demo --host 0.0.0.0 --allow-public --no-browser
```

`read_only` disables recording, replay, import, notes, and deletion over the network. Lower
`max_sessions` to what the machine can compute, and expect that visitors use all of it. There is
no per-user rate limit; use the proxy for that.

## Docker

```bash
docker build -t streamlens .
docker run --rm -p 127.0.0.1:7860:7860 -e STREAMLENS_AUTH_TOKEN=change-me streamlens
```

Open `http://127.0.0.1:7860/?token=change-me`. The image runs as an unprivileged user, contains
the `ui` extra, and has a health check on `/api/health`. Mount a volume at `/data` to keep
recordings, and your application at `/app`:

```bash
docker run --rm -p 127.0.0.1:7860:7860 -v "$PWD:/app:ro" -v lens:/data \
  -e STREAMLENS_AUTH_TOKEN=change-me streamlens run /app/app.py
```

## Several processes

Live sessions exist in the memory of one process. Do not start several Uvicorn workers; run
separate instances, or route each client to one instance ("sticky sessions"). Recordings may share
one store on a local disk. SQLite does not work reliably on network file systems.

## Mount in an existing application

```python
from fastapi import FastAPI
import streamlens as sl

app = sl.App("Lens", store="./sessions")
app.stream(lambda value: value, input="json", output="json", name="echo")

server = FastAPI()
server.mount("/lens", app.asgi(allowed_hosts=("example.com",)))
```

Host, Origin, and token checks apply to the mounted part only.

## WebRTC

FastRTC needs a TURN relay on hosted servers; see
[Gradio and WebRTC](../tutorials/gradio-and-webrtc.md#webrtc-with-fastrtc).
