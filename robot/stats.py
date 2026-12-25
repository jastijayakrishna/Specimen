"""Comparisons that rounding cannot tip, and the rank correlation."""

from typing import Any

import numpy as np
from scipy.stats import spearmanr

TOLERANCE = 1e-9   # rates here are means of at most a few thousand 0/1 outcomes: rounding errors are near 1e-17, real steps at least 1e-4


def at_least(x: Any, bound: float) -> Any:
    """x ≥ bound with x's rounding ignored: 16 more falls in 160 is 0.09999999999999998 in floating point, and meets 0.10."""
    return np.greater_equal(x, bound - TOLERANCE)


def above(x: Any, line: float) -> Any:
    """x > line with rounding ignored: a value on the line up to rounding is not above it."""
    return np.greater(x, line + TOLERANCE)


def rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rank correlation."""
    return float(spearmanr(x, y).statistic)  # type: ignore[attr-defined]
