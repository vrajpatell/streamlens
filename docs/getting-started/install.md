# Installation

StreamLens needs Python 3.11 or later and runs on Linux, macOS, and Windows. A GPU, Docker, a
database server, or a cloud account is never required.

!!! warning "The package on PyPI named `streamlens` is a different project"
    This project is distributed as **`streamlens-ml`** and imported as `streamlens`. The unrelated
    `streamlens` package installs a module with the same name, so the two cannot share an
    environment. `streamlens doctor` detects the conflict.

## From source

The first release is not on PyPI yet, so install from a checkout. The dashboard is built with
Node.js 22 or later.

```bash
git clone https://github.com/vrajpatell/streamlens.git
cd streamlens
npm ci && npm run build
pip install ".[ui]"
```

Without Node.js, set `STREAMLENS_SKIP_FRONTEND=1` before `pip install`. The Python API and the
streaming server work; only the dashboard pages are missing.

## Extras

After the first release, `pip install "streamlens-ml[ui]"` replaces the steps above. The base
package depends on NumPy and Pydantic only.

| Extra | Adds | Main dependency |
|---|---|---|
| `ui` | Server, dashboard, image codecs, memory metrics | FastAPI, Uvicorn, Pillow, psutil |
| `video`, `audio` | Reading video and compressed audio files | PyAV |
| `huggingface` | Transformers, Hub, and Datasets helpers | PyTorch, Transformers, Datasets |
| `gradio` | Gradio panels | Gradio 5 or 6 |
| `webrtc` | WebRTC transport | FastRTC (currently requires Gradio 5) |
| `tracking` | Local experiment tracking | Trackio |
| `onnx` | ONNX models, object detection | ONNX Runtime, huggingface-hub, Pillow |
| `mcp` | Read-only MCP server for agents | MCP SDK 2 |
| `all` | All of the above | |

## Check the installation

```bash
streamlens doctor
```

The command reports versions, optional packages, the session store, and known conflicts.
