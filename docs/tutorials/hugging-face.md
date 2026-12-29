# Hugging Face models and datasets

```bash
pip install "streamlens-ml[ui,huggingface]"
```

## Stream a pipeline

A Transformers pipeline is already a valid processor. StreamLens converts camera frames to PIL
images and audio to the model's sampling rate before calling it.

<!-- needs: hub -->
```python
import streamlens as sl
from transformers import pipeline

classifier = pipeline("image-classification", model="google/mobilenet_v2_1.0_224")
sl.stream(classifier, name="classify", input="webcam", output="predictions")
sl.launch()
```

Inside your own function, ask for a PIL image with a type annotation. Transformers does not accept
NumPy arrays:

<!-- needs: hub -->
```python
import PIL.Image
import streamlens as sl
from transformers import pipeline

classifier = pipeline("image-classification", model="google/mobilenet_v2_1.0_224")


@sl.stream(input="webcam", output="predictions")
def top_three(frame: PIL.Image.Image):
    return classifier(frame, top_k=3)
```

## Load models carefully

`load_pipeline` is `transformers.pipeline` with conservative defaults:

<!-- needs: hub -->
```python
from streamlens.integrations.transformers import load_pipeline

classifier = load_pipeline(
    "image-classification",
    "google/mobilenet_v2_1.0_224",
    revision="main",  # a commit hash keeps later runs on the same weights
    offline=False,  # True: use the local cache, never the network
    call_options={"top_k": 3},
)
```

- Weights must be safetensors. Pickle files can run code; allow them with `allow_pickle=True`.
- Code from a model repository never runs unless you pass `allow_remote_code=True` **and** a full
  commit hash.
- A branch or tag is resolved to its exact commit first. That commit, or a fingerprint of a local
  directory, is stored with every recording. A plain `transformers.pipeline` does not tell which
  commit it loaded; pass `revision=` to `@sl.stream` to record it.

Find and check models before using them:

<!-- needs: hub -->
```python
from streamlens.integrations.hub import cached_models, describe_model, find_models

for model in find_models("image-classification", limit=5):
    print(model.id, model.license, model.downloads)

details = describe_model("google/mobilenet_v2_1.0_224")
print(details.commit, details.size_bytes, details.safetensors, details.custom_code)
print([model["id"] for model in cached_models()])
```

Private and gated models use your existing login (`hf auth login` or `HF_TOKEN`). StreamLens does
not read or store the token itself.

## Detect objects

`load_detector` runs a detection model with ONNX Runtime. PyTorch is not needed:

```bash
pip install "streamlens-ml[ui,onnx]"
python examples/12_object_detection.py
```

<!-- needs: hub -->
```python
import streamlens as sl
from streamlens.integrations.onnx import draw_detections, load_detector

for name, quantized in (("detector", False), ("detector-8bit", True)):
    detector = load_detector("Xenova/yolos-tiny", quantized=quantized, size=320)
    sl.stream(detector, name=name, input="webcam", output="predictions", render=draw_detections)
sl.launch()
```

In the Playground, choose one of them, set **Compare with** to the other, and start the camera or a
[video file](../guides/dashboard.md#use-a-video-file).

- `size` is the shorter side of the image in pixels. Smaller is faster but misses small objects.
- The repository needs `config.json`, `preprocessor_config.json`, and an ONNX file with the outputs
  `logits` and `pred_boxes`. Tested with `Xenova/yolos-tiny`. Wrap other models with `OnnxModel`.
- 8-bit weights make the file smaller: 9.7 instead of 26 MB here. They are not always faster, and
  some answers change, possibly in another way on another processor. Measure on your own pictures
  with the [Compare page](../guides/dashboard.md) before you switch.

## Speech and text

```bash
python examples/03_speech_recognition.py --model openai/whisper-tiny.en
python examples/04_streaming_text.py --model HuggingFaceTB/SmolLM2-135M-Instruct
```

- `SpeechRecognizer(pipeline)` transcribes the current segment every second and marks it final
  after a pause.
- `TextGenerator.from_pretrained(model)` yields text as it is generated and stops within one token
  when the user cancels.

## Evaluate on a dataset

<!-- needs: datasets -->
```python
import datasets
import streamlens as sl
from PIL import Image
from streamlens.demo import classify_shapes, classify_shapes_fixed
from streamlens.integrations.datasets import DatasetSource

items = list(sl.SyntheticFrames(40, dim_from=20).items())
data = datasets.Dataset.from_dict(
    {
        "image": [Image.fromarray(item.value) for item in items],
        "label": [item.label for item in items],
    }
)

source = DatasetSource(data, sample=20, seed=7)
report = sl.compare(
    {"v1": classify_shapes, "v2": classify_shapes_fixed}, source, output="predictions"
)
report.show()
```

Pass a Hub name instead of a loaded dataset to stream it without downloading everything:
`DatasetSource("ylecun/mnist", split="test", sample=200, seed=7)`. The same revision, seed, and
buffer size select the same examples every time. Accuracy appears only when the data has labels.

`to_dataset(session)` goes the other way and turns a recording into a `datasets.Dataset`. It
uploads nothing.
