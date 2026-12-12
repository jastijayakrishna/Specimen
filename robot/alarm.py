"""When an alarm fires: a score must stay above its threshold for three rows, and thresholds come from quiet walking alone."""

from collections.abc import Sequence

import numpy as np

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


def held_maxima(table: np.ndarray, rows: int = PERSIST_ROWS) -> np.ndarray:
    """Each run's highest held score, from a table [run, row]: held_score(run).max() for every run at once."""
    if table.shape[1] < rows:
        return np.full(len(table), -np.inf)
    return _held(table.T, rows).max(axis=0)


def first_alarm(score: np.ndarray | Sequence[float], threshold: float, rows: int = PERSIST_ROWS) -> int | None:
    """Row of the first alarm, or None."""
    above = np.flatnonzero(held_score(score, rows) > threshold)
    return int(above[0]) if len(above) else None


def conformal_threshold(run_maxima: np.ndarray | list[float], alpha: float = 0.05) -> float:
    """Threshold that a new quiet run's maximum score exceeds with probability <= alpha.

    With n runs this is the ceil((n + 1)(1 - alpha))-th smallest maximum; with 40 runs and alpha = 0.05, the 39th. Infinite when
    there are too few runs to promise alpha. The promise holds on average over calibration sets; one set's can sit well above alpha."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    m = np.asarray(run_maxima, dtype=float)
    if m.ndim != 1 or np.isnan(m).any():
        raise ValueError("Calibration requires one non-NaN maximum per run")
    rank = int(np.ceil((len(m) + 1) * (1 - alpha)))
    return float(np.sort(m)[rank - 1]) if rank <= len(m) else float(np.inf)


def threshold_matching(maxima: np.ndarray | Sequence[float], target: int) -> tuple[float, int]:
    """The threshold exceeded by `target` of the maxima (or the closest count; ties: the smaller count, then the higher threshold), and that count."""
    values = np.asarray(maxima, float)
    if len(values) == 0:
        return float(np.inf), 0
    candidates = np.unique(values)

    def count(threshold: float) -> int:
        return int(np.sum(values > threshold))

    options = [float(candidates.min() - 1.0), *[float(v) for v in candidates], float(candidates.max() + 1.0)]
    chosen = min(options, key=lambda threshold: (abs(count(threshold) - target), count(threshold), -threshold))
    return chosen, count(chosen)
