# Plugins

A plugin bundles extensions under a name:

```python
import numpy as np
import streamlens as sl
from streamlens.plugins import Plugin


def false_color(input, output):
    """Draw a score between 0 and 1 as a red overlay."""
    drawn = input.copy()
    drawn[..., 0] = np.maximum(drawn[..., 0], int(output["score"] * 255))
    return drawn


plugin = Plugin(name="false-color", version="1.0", renderers={"false-color": false_color})

app = sl.App()
app.use(plugin)


@app.stream(input="image", output="json", render="false-color")
def brightness(frame):
    return {"score": float(frame.mean() / 255)}
```

## Extension points

| Field | Signature | Used by |
|---|---|---|
| `inputs` | `factory(**options)` returning an input source | `source={"type": "plugin", ...}` |
| `renderers` | `(input, output) -> image` | `render="name"` |
| `model_adapters` | `supports(model)`, `adapt(model)` | Any model passed to StreamLens |
| `metrics` | class with `update(input, output, label)` and `value()` | `metrics=["name"]` |
| `trackers` | `factory(project)` returning a tracker | `tracking="name"` |
| `comparators` | `(baseline, candidate) -> bool, str, or Difference` | `comparator="name"` |
| `stages` | `value -> value` | `preprocess=["name"]`, `postprocess=["name"]` |
| `blob_backends` | object with `write`, `read`, `delete` | `Store(root, blobs=backend)` |

## Publish a plugin

Refer to the `Plugin` object in `pyproject.toml`:

```toml
[project.entry-points."streamlens.plugins"]
false-color = "my_package:plugin"
```

After installation, `app.use("false-color")` or `streamlens run app.py --plugin false-color`
enables it. **Installing a package never activates it**, because plugins run with the full rights
of your process. `streamlens doctor` lists what is installed without importing it.

`Plugin.api_version` guards against incompatible releases. It changes only when one of the
protocols above does.

## Examples

[`examples/plugins`](https://github.com/vrajpatell/streamlens/tree/main/examples/plugins) has
three complete packages: a heat map renderer, a JSON Lines tracker, and word error rate.
