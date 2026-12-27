# Migration and versioning

## Coming from plain Gradio or FastRTC

Keep your interface. Register the function with StreamLens, then add panels or wrap the handler:

| You have | Use |
|---|---|
| `gr.Image(streaming=True)` with `.stream(fn)` | `app.stream(fn, ...)` and `live_panel(app, name)` |
| An existing `gr.Interface` or `gr.Blocks` | `from_gradio(demo)` lists its functions as streams |
| `fastrtc.Stream(handler, ...)` | `create_stream(app, name)` |
| A script that loops over a video | `recording.run(fn, source="video.mp4")` |

## Version policy

StreamLens follows [semantic versioning](https://semver.org). Before 1.0:

- `0.x.0` may change public interfaces. The changelog lists each change with a replacement.
- `0.x.y` contains fixes only.
- Where possible, a removed name works with a `DeprecationWarning` for one minor release.

Separately versioned:

| Interface | Version | Promise |
|---|---|---|
| Streaming protocol | `1.0` | Clients of the same major version keep working |
| Session store | integer | Newer releases migrate older stores. Older releases refuse newer ones |
| `.slens` bundles | integer | Every release reads all earlier formats |
| Plugin API | integer | Changes when an extension protocol changes |

There are no earlier releases to migrate from.
