# Dashboard

```bash
streamlens run app.py     # your application
streamlens demo           # built-in sample data
streamlens serve          # recorded sessions only
```

The address is `http://127.0.0.1:7860`. All pages work offline and show data from this server
only. In demo mode a label says so.

| Page | Use it to |
|---|---|
| **Playground** | Run a stream on the camera, microphone, a video file, text, or generated data, alone or next to a second stream; see drops, latency, and errors as they happen |
| **Sessions** | Find, inspect, annotate, verify, export, import, and delete recordings |
| **Replay** | Compare two runs frame by frame, starting at the first difference, and [test possible causes](replay.md#investigate-a-change) |
| **Compare** | Measure several streams on the same recorded inputs |
| **Performance** | See percentiles per stage and past benchmark results |
| **Console** | Follow server events, errors, and tracebacks |

![Playground running the shape classifier](../images/playground-dark.png)

## Use the microphone or a camera

- The input panel shows which microphone is used and how loud it is. Choose another one in the setup;
  browsers list them after access was allowed once.
- The browser's noise suppression and automatic volume are off, so the stream gets what the microphone
  hears.
- If the connection cannot carry all camera images, frames are skipped and images get smaller. A
  message says how many are sent and at what size. See
  [Troubleshooting](../troubleshooting.md).

## Use a video file

Choose **Video file** as the source and pick a file. Your browser opens it and sends the frames
like those of a camera; the file itself is never uploaded.

- "Frames per second" is how many frames of each second of the video are sent. Each of them reaches
  the model: a slow model takes longer, but nothing is dropped.
- The browser must be able to decode the file. MP4 with H.264 and WebM work in most browsers.
- To process a file in Python instead, use it as a source: `recording.run(model, source="clip.mp4")`.

## Compare two streams live

**Compare with** runs a second stream on exactly the same inputs. The page shows both outputs, both
timings, and how often both gave the same labels.

- That count is strict: one additional faint detection makes an input different. The Replay page
  applies [tolerances](replay.md#tolerances) instead.
- Both streams share the machine, so each is slower than alone. Measure speed on the Compare page,
  which runs one stream after the other.
- With "Record this session", both runs are recorded, and a link opens them on the Replay page. For a
  camera or a video file, replaying them later also needs "Store the raw images".

## Keyboard

| Key | Replay page |
|---|---|
| <kbd>←</kbd> <kbd>→</kbd> | Previous, next frame (<kbd>Shift</kbd>: ten frames) |
| <kbd>n</kbd> <kbd>p</kbd> | Next, previous difference |
| <kbd>Space</kbd> | Play or pause |

## What the latency numbers mean

- **Round trip**: from sending an input in the browser until its result arrives, on the browser's
  clock.
- **Total**: from the server accepting the input until the result is ready, on the server's clock.
- **Queue**, **Preprocess**, **Inference**, **Postprocess**: parts of the total.

Browser and server clocks are not synchronized, so StreamLens never shows a one-way network time.
