import numpy as np
import pytest

from catch.calibrate import conformal_threshold
from catch.score import bootstrap_ci, first_alarm, in_time, summarize


def test_conformal_threshold_is_39th_of_40_at_five_percent():
    maxima = np.arange(1.0, 41.0)
    assert conformal_threshold(maxima, alpha=0.05) == 39.0


def test_conformal_threshold_is_infinite_when_too_few_runs():
    assert conformal_threshold(np.arange(10.0), alpha=0.05) == np.inf


def test_first_alarm_needs_three_rows_in_a_row_above_threshold():
    s = np.array([0, 9, 9, 0, 9, 9, 9, 0.0])
    assert first_alarm(s, 5.0) == 6                 # the third of three consecutive rows
    assert first_alarm(np.array([0, 9, 9, 0.0]), 5.0) is None


def test_alarm_counts_as_in_time_up_to_half_a_second_after_onset():
    assert in_time(alarm=150, onset=100) and in_time(alarm=20, onset=100)
    assert not in_time(alarm=151, onset=100) and not in_time(alarm=None, onset=100)


def test_alarm_before_an_injected_mishap_is_a_false_alarm_not_a_catch():
    assert not in_time(alarm=40, onset=100, not_before=60)
    assert in_time(alarm=60, onset=100, not_before=60)


def test_summarize_reports_catch_rate_false_alarms_and_reaction_time():
    out = summarize(fail_alarms=[110, None, 300, 90], fail_onsets=[100, 100, 100, 100], clean_alarms=[None, None, 5, None])
    assert out["catch_rate"] == 0.5 and out["false_alarm_rate"] == 0.25
    assert out["median_reaction_s"] == pytest.approx(0.0)     # alarms at +0.10 s and -0.10 s


def test_bootstrap_interval_contains_the_mean():
    lo, hi = bootstrap_ci(np.array([1, 0, 1, 1, 0, 1, 1, 1.0]), np.random.default_rng(0))
    assert lo < 0.75 < hi
