"""Scoring of alarms against truth (spec section 9)."""
import numpy as np
from scipy.stats import binomtest

from catch.world import SIM_HZ

PERSIST_ROWS = 3                    # an alarm needs 30 ms above threshold
IN_TIME_ROWS = int(0.5 * SIM_HZ)    # caught in time: at most 0.5 s after the trouble starts


def held_score(score, rows=PERSIST_ROWS):
    """Row t holds the lowest score of the last `rows` rows, so one threshold test covers persistence."""
    s = np.asarray(score, dtype=float)
    s = np.where(np.isnan(s), np.inf, s)        # a reading that is not a number is itself a fault: it alarms
    out = s.copy()
    for d in range(1, rows):
        out[d:] = np.minimum(out[d:], s[:-d])
    out[:rows - 1] = -np.inf
    return out


def score_table(scores):
    """Runs of different lengths as one table (run, row), padded with -inf."""
    table = np.full((len(scores), max(len(s) for s in scores)), -np.inf)
    for i, s in enumerate(scores):
        table[i, :len(s)] = s
    return table


def held_maxima(table, rows=PERSIST_ROWS):
    """Each run's highest held score, from a score_table: held_score(run).max() for every run at once."""
    if table.shape[1] < rows:
        return np.full(len(table), -np.inf)
    table = np.where(np.isnan(table), np.inf, table)
    held = table[:, rows - 1:].copy()
    for d in range(1, rows):
        held = np.minimum(held, table[:, rows - 1 - d:table.shape[1] - d])
    return held.max(axis=1)


def first_alarm(score, threshold, rows=PERSIST_ROWS):
    """Row of the first alarm, or None."""
    above = np.flatnonzero(held_score(score, rows) > threshold)
    return int(above[0]) if len(above) else None


def in_time(alarm, onset, not_before=0) -> bool:
    """Caught in time: the first alarm comes no later than 0.5 s after the trouble starts.

    Earlier alarms count, but not ones before `not_before`, the row where an injected
    mishap happened: nothing was wrong yet, so that alarm is a false alarm.
    """
    return alarm is not None and not_before <= alarm <= onset + IN_TIME_ROWS


def summarize(fail_alarms, fail_onsets, clean_alarms) -> dict:
    caught = [in_time(a, o) for a, o in zip(fail_alarms, fail_onsets)]
    react = [(a - o) / SIM_HZ for a, o, c in zip(fail_alarms, fail_onsets, caught) if c]
    return {
        "failures": len(caught), "clean_runs": len(clean_alarms),
        "catch_rate": float(np.mean(caught)) if caught else None,
        "false_alarm_rate": float(np.mean([a is not None for a in clean_alarms])) if clean_alarms else None,
        "median_reaction_s": float(np.median(react)) if react else None,
    }


def proportion_ci(hits):
    """Exact (Clopper-Pearson) 95% interval for a rate from per-episode hits. Unlike the bootstrap it has width when every episode agrees."""
    interval = binomtest(int(np.sum(hits)), len(hits)).proportion_ci()
    return float(interval.low), float(interval.high)


def bootstrap_ci(values, rng, n=2000, level=0.95):
    """Percentile bootstrap interval for the mean of per-episode values. For a rate use proportion_ci."""
    v = np.asarray(values, dtype=float)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, 1 - (1 - level) / 2))
