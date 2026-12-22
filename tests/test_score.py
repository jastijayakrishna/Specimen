import numpy as np
import pytest

from robot.recovery.alarm import conformal_threshold, first_alarm, held_maxima, held_score
from robot.recovery.run import calibration, path, stage2_alarm
from robot.stats import bootstrap_ci


def test_conformal_threshold_is_39th_of_40_at_five_percent():
    maxima = np.arange(1.0, 41.0)
    assert conformal_threshold(maxima, alpha=0.05) == 39.0


def test_conformal_threshold_is_infinite_when_too_few_runs():
    assert conformal_threshold(np.arange(10.0), alpha=0.05) == np.inf


def test_first_alarm_needs_three_rows_in_a_row_above_threshold():
    s = np.array([0, 9, 9, 0, 9, 9, 9, 0.0])
    assert first_alarm(s, 5.0) == 6                 # the third of three consecutive rows
    assert first_alarm(np.array([0, 9, 9, 0.0]), 5.0) is None


def test_bootstrap_interval_contains_the_mean():
    lo, hi = bootstrap_ci(np.array([1, 0, 1, 1, 0, 1, 1, 1.0]), np.random.default_rng(0))
    assert lo < 0.75 < hi


def test_table_of_runs_gives_the_same_held_maximum_as_each_run_alone():
    rng = np.random.default_rng(0)
    runs = [rng.normal(size=n) for n in (3, 7, 50, 4, 2)]
    alone = [held_score(r).max() for r in runs]
    table = np.full((len(runs), 50), -np.inf)
    for i, r in enumerate(runs):
        table[i, :len(r)] = r
    assert np.array_equal(held_maxima(table), alone)
    assert alone[-1] == -np.inf                     # too short for any score to last three rows


def test_a_score_that_is_not_a_number_raises_the_alarm_instead_of_silencing_it():
    broken = np.zeros(20)
    broken[10:] = np.nan
    assert first_alarm(broken, 1.0) == 12 and held_maxima(broken[None])[0] == np.inf
    assert first_alarm(np.zeros(20), 1.0) is None


def test_malformed_calibration_cannot_silently_disable_alarms():
    with pytest.raises(ValueError, match="alpha"):
        conformal_threshold([1.0], alpha=-0.5)
    with pytest.raises(ValueError, match="maximum per run"):
        conformal_threshold([1.0, np.nan])


@pytest.mark.slow
@pytest.mark.skipif(not path(None, None).exists(), reason="needs Stage 2's recording")
def test_the_published_stage_2_alarm_is_the_one_rebuilt_from_its_recording() -> None:
    expected, threshold, _, _ = calibration()
    saved_expected, saved_threshold = stage2_alarm()
    assert np.array_equal(saved_expected, expected) and saved_threshold == threshold
