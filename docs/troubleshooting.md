# Troubleshooting

Start with `streamlens doctor`.

**`ModuleNotFoundError` or strange import errors after installing**
:   You may have the unrelated `streamlens` package. Run `pip uninstall streamlens`, then
    reinstall `streamlens-ml`.

**"The dashboard was not built"**
:   The checkout has no compiled frontend. Run `npm ci && npm run build`. Released wheels
    include it.

**The camera or microphone button does nothing**
:   Browsers allow devices only on `localhost` and HTTPS. An address such as
    `http://192.168.1.5:7860` does not qualify. Check the permission in the address bar and that
    no other program uses the camera. The *Generated* source works without a device.

**The microphone delivers only silence**
:   The browser opened a microphone, but no sound arrives from it. It may be muted by a key or in the
    system settings, or it may be the wrong one: press **Stop** and choose another under
    **Microphone**. The input panel shows how loud it is.

**"Slow connection" with the camera**
:   The images do not fit through your upload. The Playground then skips frames, so that the delay
    stays short, and makes images smaller, down to 320 pixels. The model sees these smaller images.
    To always get the full size, untick **Send smaller images if the connection is slow** under
    *Queue settings*. Running StreamLens on your own computer avoids the upload.

**"Origin is not allowed" (403) or "Host is not allowed" (421)**
:   The page or proxy uses an address the server does not know. Add it to `allowed_origins` or
    `allowed_hosts`; see [deployment](guides/deployment.md).

**Many dropped frames**
:   Expected when the model is slower than the camera: the default policy keeps the newest frame.
    Look at *Inference* on the Performance page, then lower the frame rate, use a smaller model, or
    choose `backpressure="block"` for data that must be complete.

**The delay grows while frames per second look fine**
:   Something queues before StreamLens. Reduce `queue_size` to 1 or 2.

**"Inputs were not recorded" when replaying**
:   The session came from a camera or microphone without consent to store raw data. Record again
    with **Store the raw images** ticked.

**A replay of the same model reports differences**
:   See [why a replay can differ](guides/replay.md#why-a-replay-can-differ-with-the-same-model).

**The port is already in use**
:   Pass `--port 0` to pick a free one.

**`BrokenProcessPool` or "cannot pickle" with `executor="process"`**
:   The function must be importable by name from a module, not defined in the script or a notebook
    cell.

**A Transformers pipeline rejects the frame**
:   Annotate the parameter: `def classify(frame: PIL.Image.Image)`. See the
    [tutorial](tutorials/hugging-face.md).

**`pip` installs Gradio 5**
:   The `webrtc` and `all` extras need it, because FastRTC does not support Gradio 6 yet.

If this does not help, open an issue with the output of `streamlens doctor --json`.
