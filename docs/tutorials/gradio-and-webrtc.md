# Gradio and WebRTC

## Panels in a Gradio interface

```bash
pip install "streamlens-ml[gradio]"
```

<!-- needs: gradio -->
```python
import gradio as gr
from streamlens.demo import create_demo_app
from streamlens.integrations.gradio import comparison_panel, live_panel, session_viewer

app = create_demo_app()

with gr.Blocks(analytics_enabled=False) as demo:
    with gr.Tab("Live"):
        live_panel(app, "shapes-baseline")
    with gr.Tab("Sessions"):
        session_viewer(app)
    with gr.Tab("Compare"):
        comparison_panel(app)
```

`create_blocks(app)` builds all of this for you. Gradio reports usage statistics by default;
`create_blocks` turns that off, and your own `gr.Blocks` can do so as above or with
`GRADIO_ANALYTICS_ENABLED=False`.

## Inside an existing FastAPI application

<!-- needs: gradio -->
```python
from fastapi import FastAPI
from streamlens.demo import create_demo_app
from streamlens.integrations.gradio import mount

server = FastAPI()
mount(create_demo_app(), server, path="/streamlens")
```

The StreamLens dashboard can be mounted the same way: `server.mount("/lens", app.asgi())`.

## WebRTC with FastRTC

The built-in WebSocket delivers every result and needs no setup. WebRTC adapts to bad networks by
lowering quality and skipping late packets, which suits live video over the internet.

<!-- needs: fastrtc -->
```python
from fastapi import FastAPI
from streamlens.demo import create_demo_app
from streamlens.integrations.fastrtc import create_stream

stream = create_stream(create_demo_app(), "shapes-baseline", max_connections=4)
server = FastAPI()
stream.mount(server)  # adds /webrtc/offer
print(stream.metrics())  # measurements per connection
```

The browser receives its own video back with the newest result drawn on it.
`stream.output_stream(webrtc_id)` yields the results as data.

On one machine or local network this works as is. A hosted server is normally behind a firewall
that blocks WebRTC, so `create_stream(..., mode="hosted", turn=...)` requires a TURN relay, for
example one of FastRTC's `get_*_turn_credentials` functions.

!!! note
    FastRTC 0.0.34 requires Gradio 5, so the `webrtc` and `all` extras install Gradio 5. The
    `gradio` extra alone installs Gradio 6. Both are tested.

## Hugging Face Spaces

[`examples/space`](https://github.com/vrajpatell/streamlens/tree/main/examples/space) contains the
files for a Space: a sample-data tour that needs no camera, a privacy notice, and
troubleshooting.
