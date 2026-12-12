"""Paired comparison of falls on the same pushes, and the intervals reported with every rate."""

from typing import Any

import numpy as np
from scipy.stats import binomtest


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n: int = 2000, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-push values."""
    v = np.asarray(values, dtype=float)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, 1 - (1 - level) / 2))


def compare(ours: np.ndarray, theirs: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """Falls under our rule against falls under theirs on the same states: the paired difference, its bootstrap interval, and the exact McNemar test."""
    prevented, caused = int(np.sum(theirs & ~ours)), int(np.sum(ours & ~theirs))
    return {
        "difference_in_fall_rate": float(np.mean(ours) - np.mean(theirs)),
        "ci95": list(bootstrap_ci(ours.astype(float) - theirs, rng)),
        "falls_prevented": prevented,
        "falls_caused": caused,
        "mcnemar_p": float(binomtest(caused, caused + prevented).pvalue) if caused + prevented else 1.0,
    }


def share(hits: Any) -> dict[str, Any]:
    """With the exact (Clopper-Pearson) 95% interval."""
    k, n = int(np.sum(hits)), len(hits)
    return {"count": k, "of": n, "ci95": np.round(binomtest(k, n).proportion_ci(), 3).tolist() if n else None}


def quartiles(seconds: np.ndarray) -> list[float] | None:
    """Return [min, q25, median, q75, max] rounded to 0.01 s, or None if empty."""
    return np.quantile(seconds, [0, 0.25, 0.5, 0.75, 1]).round(2).tolist() if len(seconds) else None
