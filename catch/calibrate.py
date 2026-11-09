"""Alarm thresholds from successful runs only (spec 8.3)."""
import numpy as np


def conformal_threshold(run_maxima, alpha=0.05):
    """Threshold that a new successful run's maximum score exceeds with probability <= alpha.

    With n runs this is the ceil((n + 1)(1 - alpha))-th smallest maximum; with 40 runs and
    alpha = 0.05, the 39th. Infinite when there are too few runs to promise alpha.
    """
    m = np.sort(np.asarray(run_maxima, dtype=float))
    rank = int(np.ceil((len(m) + 1) * (1 - alpha)))
    return float(m[rank - 1]) if rank <= len(m) else np.inf
