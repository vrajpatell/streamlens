# Comparing and benchmarking

## Compare models on the same inputs

```python
import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed

report = sl.compare(
    {"baseline": classify_shapes, "candidate": classify_shapes_fixed},
    dataset=sl.SyntheticFrames(60, dim_from=30),
    output="predictions",
    trials=3,
)
report.show()
report.save("comparison.md")
```

The first model is the baseline. All inputs are loaded first, every model warms up, and with
several trials the models take turns so that thermal throttling affects them equally.

Accuracy appears only when the dataset has labels, given as `{"input": ..., "label": ...}`,
`(input, label)`, or by the source. A failed input counts as a wrong answer.

## Measure one model

```python
result = sl.benchmark(classify_shapes, sl.SyntheticFrames(100), warmup=10, trials=3)
print(result.throughput, result.latency["inference"].p95, result.trial_spread)
```

```bash
streamlens benchmark app.py --stream detect --inputs 500 -o benchmark.md
```

Results of the command are kept with the session store and appear on the **Performance** page.

## Read the numbers with care

- `trial_spread` shows how much throughput varied between trials. Above roughly 10%, close other
  programs or run longer before drawing conclusions.
- Percentiles need samples: a p99 from 50 inputs is essentially the maximum.
- Memory is that of the whole Python process.
- Decoding and network time are excluded here and included in the dashboard's *Round trip*.
- Numbers from different machines are not comparable. Reports contain hardware and versions.

The project's own measurements are in [Performance](../performance.md).
