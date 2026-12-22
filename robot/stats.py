"""Paired comparison of falls on the same pushes, and the intervals reported with every rate."""

from typing import Any

import numpy as np
from scipy.stats import binomtest

TOLERANCE = 1e-9   # rates here are means of at most a few thousand 0/1 outcomes: rounding errors are near 1e-17, real steps at least 1e-4


def at_least(x: Any, bound: float) -> Any:
    """x ≥ bound with x's rounding ignored: 16 more falls in 160 is 0.09999999999999998 in floating point, and meets 0.10."""
    return np.greater_equal(x, bound - TOLERANCE)


def flag_rule(found: float | None, *false: float | None) -> bool:
    """At least 80% of the dangerous found and at most 10% of each other group flagged; a missing share is no evidence, so it fails."""
    return found is not None and None not in false and found >= 0.8 and all(f <= 0.10 for f in false)  # type: ignore[operator]


def above(x: Any, line: float) -> Any:
    """x > line with rounding ignored: a value on the line up to rounding is not above it."""
    return np.greater(x, line + TOLERANCE)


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
