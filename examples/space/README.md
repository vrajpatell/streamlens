---
title: StreamLens Regression Detective
emoji: 🔎
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Find the frame where a model update goes wrong
---

# StreamLens on Hugging Face Spaces

Runs on the free CPU hardware and downloads no model.

- **Sample data** works without a camera: move through a recorded scene and watch two versions of
  a classifier disagree from frame 120 on.
- **Live** uses your camera, if you allow it.

## Privacy

Camera frames are sent to this Space, processed in memory, and discarded. Nothing is recorded, and
no analytics are collected. The recorded sessions shown here contain synthetic images only.

## Publish your own copy

1. Create a Space with the Gradio SDK.
2. Upload the files of this directory.
3. Until `streamlens-ml` is on PyPI, keep the Git URL in `requirements.txt`.

## Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| The camera stays black | Allow camera access for `huggingface.co` and reload. Some browsers block cameras inside frames; open the Space's direct `*.hf.space` address. |
| "Queue is full" or slow results | Free Spaces share two CPU cores. Duplicate the Space for private use. |
| WebRTC does not connect | Spaces need a TURN relay for WebRTC. This app uses Gradio's own streaming instead. |
| The Space sleeps | Free Spaces stop after inactivity and start again on the next visit. |
