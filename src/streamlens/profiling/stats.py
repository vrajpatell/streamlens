from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from streamlens.schemas.records import Summary


def summarize(samples: Iterable[float]) -> Summary | None:
    """Describe ``samples``; ``None`` when there are none.

    The standard deviation is the sample deviation (``ddof=1``), or 0 for a single value.
    """
    data = np.fromiter(samples, dtype=np.float64)
    if data.size == 0:
        return None
    p50, p90, p95, p99 = np.percentile(data, (50, 90, 95, 99))
    return Summary(
        count=int(data.size),
        mean=float(data.mean()),
        median=float(p50),
        std=float(data.std(ddof=1)) if data.size > 1 else 0.0,
        min=float(data.min()),
        max=float(data.max()),
        p50=float(p50),
        p90=float(p90),
        p95=float(p95),
        p99=float(p99),
    )
