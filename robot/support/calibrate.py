"""Alarm thresholds from successful runs only (spec 8.3)."""

import numpy as np
from scipy.stats import beta


def _calibration_sample(run_maxima: np.ndarray | list[float], alpha: float) -> np.ndarray:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    sample = np.asarray(run_maxima, dtype=float)
    if sample.ndim != 1 or np.isnan(sample).any():
        raise ValueError("Calibration requires one non-NaN maximum per run")
    return np.sort(sample)


def conformal_threshold(run_maxima: np.ndarray | list[float], alpha: float = 0.05) -> float:
    """Threshold that a new successful run's maximum score exceeds with probability <= alpha.

    With n runs this is the ceil((n + 1)(1 - alpha))-th smallest maximum; with 40 runs and
    alpha = 0.05, the 39th. Infinite when there are too few runs to promise alpha.

    The promise holds on average over calibration sets; one set's threshold can sit well above alpha.
    """
    m = _calibration_sample(run_maxima, alpha)
    rank = int(np.ceil((len(m) + 1) * (1 - alpha)))
    return float(m[rank - 1]) if rank <= len(m) else float(np.inf)


def confident_threshold(run_maxima: np.ndarray | list[float], alpha: float = 0.05, confidence: float = 0.95) -> float:
    """Threshold whose own false-alarm rate is at most alpha, with the given confidence.

    The share of new successful runs above the r-th smallest of n maxima follows Beta(n + 1 - r, r).
    This is the smallest r for which that share is at most alpha with the given confidence.
    Infinite when even the largest maximum cannot promise it (fewer than 59 runs for 5% and 95%).
    """
    m = _calibration_sample(run_maxima, alpha)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    ranks = np.arange(1, len(m) + 1)
    enough = np.flatnonzero(beta.cdf(alpha, len(m) + 1 - ranks, ranks) >= confidence)
    return float(m[enough[0]]) if len(enough) else float(np.inf)
