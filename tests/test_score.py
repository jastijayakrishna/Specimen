import numpy as np
import pytest

from catch.calibrate import confident_threshold, conformal_threshold
from catch.score import bootstrap_ci, first_alarm, held_maxima, held_score, in_time, proportion_ci, score_table, summarize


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


def test_confident_threshold_is_the_99th_of_100_for_five_percent_with_95_percent_confidence():
    # The share of new runs above the r-th smallest of n maxima follows Beta(n + 1 - r, r).
    # 99th of 100: P(share <= 5%) = 96.3%.  98th of 100: 88.2%, not enough.
    maxima = np.random.default_rng(0).permutation(np.arange(1.0, 101.0))
    assert confident_threshold(maxima, alpha=0.05, confidence=0.95) == 99.0


def test_confident_threshold_needs_59_runs_for_five_percent_with_95_percent_confidence():
    assert confident_threshold(np.arange(58.0), alpha=0.05, confidence=0.95) == np.inf
    assert confident_threshold(np.arange(59.0), alpha=0.05, confidence=0.95) == 58.0     # the largest of the 59


def test_confident_threshold_is_never_below_the_plain_conformal_one():
    maxima = np.random.default_rng(1).normal(size=400)
    assert confident_threshold(maxima, 0.05, 0.95) >= conformal_threshold(maxima, 0.05)


def test_table_of_runs_gives_the_same_held_maximum_as_each_run_alone():
    rng = np.random.default_rng(0)
    runs = [rng.normal(size=n) for n in (3, 7, 50, 4, 2)]
    alone = [held_score(r).max() for r in runs]
    assert np.array_equal(held_maxima(score_table(runs)), alone)
    assert alone[-1] == -np.inf                     # too short for any score to last three rows


def test_the_interval_of_a_rate_is_exact_and_never_of_zero_width():
    assert proportion_ci(np.ones(10)) == pytest.approx((0.6915, 1.0), abs=1e-4)
    assert proportion_ci(np.zeros(49)) == pytest.approx((0.0, 0.0725), abs=1e-4)
    assert proportion_ci(np.array([1, 0, 1, 1])) == pytest.approx((0.1941, 0.9937), abs=1e-4)


def test_a_score_that_is_not_a_number_raises_the_alarm_instead_of_silencing_it():
    broken = np.zeros(20)
    broken[10:] = np.nan
    assert first_alarm(broken, 1.0) == 12 and held_maxima(broken[None])[0] == np.inf
    assert first_alarm(np.zeros(20), 1.0) is None
