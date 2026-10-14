"""Shared statistics for the Phase 21 benchmarks: bootstrap 95% confidence
intervals over items (questions, papers, PDFs), seeded so reruns agree."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 21


def bootstrap_ci(
    n_items: int,
    statistic: Callable[[np.ndarray], float],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Percentile 95% CI of `statistic(indices)` over resamples of the items
    with replacement. `statistic` receives an index array into the items."""
    if n_items == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for i in range(resamples):
        values[i] = statistic(rng.integers(0, n_items, n_items))
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return (float(lo), float(hi))


def mean_ci(values: Sequence[float]) -> dict:
    """Mean of per-item values with its bootstrap 95% CI."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"value": None, "ci95": None, "n": 0}
    lo, hi = bootstrap_ci(array.size, lambda idx: float(array[idx].mean()))
    return {"value": float(array.mean()), "ci95": [lo, hi], "n": int(array.size)}


def fmt(metric: dict | None, digits: int = 3) -> str:
    """'0.812 [0.790, 0.833]' for a metric dict; '—' when missing."""
    if not metric or metric.get("value") is None:
        return "—"
    value = f"{metric['value']:.{digits}f}"
    ci = metric.get("ci95")
    return f"{value} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else value
