# Example plugins

Three small packages that extend StreamLens the way a third party would. Each is installable on
its own and registers itself through the `streamlens.plugins` entry point.

| Package | Extension point | What it does |
|---|---|---|
| `streamlens-heatmap` | renderer | Draws a 2-D score map over the input image |
| `streamlens-jsonl` | tracker | Appends session metrics to JSON Lines files |
| `streamlens-wer` | metric, comparator | Word error rate, and tolerant transcript comparison |

```bash
pip install ./examples/plugins/streamlens-heatmap
```

```python
app.use("heatmap")


@app.stream(input="image", output="tensor", render="heatmap")
def depth(frame): ...
```

Installing a package does not enable it: each application opts in with `app.use(name)` or
`streamlens run app.py --plugin NAME`. See the [plugin guide](../../docs/guides/plugins.md).
