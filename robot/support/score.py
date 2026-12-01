"""Alarm persistence and uncertainty for paired outcomes."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest

PERSIST_ROWS = 3


def held_score(score: np.ndarray | Sequence[float], rows: int = PERSIST_ROWS) -> np.ndarray:
    """Row t holds the lowest score of the last `rows` rows, so one threshold test covers persistence."""
    return _held(np.asarray(score, dtype=float), rows)


def _held(score: np.ndarray, rows: int) -> np.ndarray:
    s = np.where(np.isnan(score), np.inf, score)  # a missing reading itself counts as a fault
    out = s.copy()
    for d in range(1, rows):
        np.minimum(out[d:], s[:-d], out=out[d:])
    out[:rows - 1] = -np.inf
    return out


def score_table(scores: Sequence[np.ndarray | Sequence[float]]) -> np.ndarray:
    """Runs of different lengths as one table (run, row), padded with -inf."""
    table = np.full((len(scores), max(len(s) for s in scores)), -np.inf)
    for i, s in enumerate(scores):
        table[i, :len(s)] = s
    return table


def held_maxima(table: np.ndarray, rows: int = PERSIST_ROWS) -> np.ndarray:
    """Each run's highest held score, from a score_table: held_score(run).max() for every run at once."""
    if table.shape[1] < rows:
        return np.full(len(table), -np.inf)
    return _held(table.T, rows).max(axis=0)


def first_crossing(held: np.ndarray, threshold: float) -> int | None:
    """First row above the threshold in an already held score, or None."""
    above = np.flatnonzero(held > threshold)
    return int(above[0]) if len(above) else None


def first_alarm(score: np.ndarray | Sequence[float], threshold: float, rows: int = PERSIST_ROWS) -> int | None:
    """Row of the first alarm, or None."""
    return first_crossing(held_score(score, rows), threshold)


def proportion_ci(hits: np.ndarray | Sequence[bool | int]) -> tuple[float, float]:
    """Exact (Clopper-Pearson) 95% interval for a rate from per-episode hits. Unlike the bootstrap it has width when every episode agrees."""
    interval = binomtest(int(np.sum(hits)), len(hits)).proportion_ci()
    return float(interval.low), float(interval.high)


def bootstrap_ci(values: np.ndarray | Sequence[float], rng: np.random.Generator, n: int = 2000, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-episode values. For a rate use proportion_ci."""
    v = np.asarray(values, dtype=float)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, 1 - (1 - level) / 2))
