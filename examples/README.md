# Examples

| File | Needs | Shows |
|---|---|---|
| [`01_offline_quickstart.py`](01_offline_quickstart.py) | `[ui]` | The full dashboard with sample data, offline |
| [`02_webcam_classification.py`](02_webcam_classification.py) | `[ui]`, optional `[huggingface]` | Camera frames through a Hugging Face model |
| [`03_speech_recognition.py`](03_speech_recognition.py) | `[ui,audio]`, optional `[huggingface]` | Live transcription with provisional and final text |
| [`04_streaming_text.py`](04_streaming_text.py) | `[ui]`, optional `[huggingface]` | Tokens, time to first token, cancellation |
| [`05_regression_detective.py`](05_regression_detective.py) | nothing | Finds the frame where a new version fails |
| [`06_cpu_optimization_lab.py`](06_cpu_optimization_lab.py) | `[huggingface,onnx]`, `onnx` | PyTorch, ONNX Runtime, and 8-bit weights |
| [`07_traffic_intelligence/`](07_traffic_intelligence/app.py) | `[ui]`, optional OpenTrace ML | Vehicle counts, forecasts, change detection |
| [`08_dataset_evaluation.py`](08_dataset_evaluation.py) | `[huggingface]` | Accuracy on a fixed sample of a dataset |
| [`09_gradio_app.py`](09_gradio_app.py) | `[gradio]` | Panels inside an existing FastAPI application |
| [`10_webrtc.py`](10_webrtc.py) | `[webrtc]` | Camera over WebRTC with FastRTC |
| [`11_mcp_agent.py`](11_mcp_agent.py) | `[mcp]` | An agent investigating a regression |
| [`12_object_detection.py`](12_object_detection.py) | `[ui,onnx]` | A real detector next to its 8-bit version, on a camera or video file |
| [`plugins/`](plugins/README.md) | - | Three installable plugins |
| [`space/`](space/README.md) | - | Files for a Hugging Face Space |
| [`typescript-client/`](typescript-client/README.md) | Node.js | The TypeScript client |

The examples that use a model work without one too, so each file can be tried offline first.
