import numpy as np
import pytest

from robot.core import START, GyroAlarm
from robot.stats import bootstrap_ci


@pytest.mark.parametrize("reading", [1.0, np.nan])
def test_the_gyro_alarm_needs_three_high_means_in_a_row_and_a_missing_reading_counts_as_high(reading: float) -> None:
    watch, rates = GyroAlarm(0.35), np.zeros(200)
    rates[20:30], rates[150:] = reading, reading                # the first spell comes before any alarm is allowed
    fired = [watch.fires({"gyro": np.array([r, 0, 9.0])}) for r in rates]           # turning about the vertical is not tilting
    first = 152 if np.isnan(reading) else 155                   # the mean over 10 rows passes 0.35 on the fourth high row
    assert fired.index(True) == first and START < first


def test_bootstrap_interval_contains_the_mean() -> None:
    lo, hi = bootstrap_ci(np.array([1, 0, 1, 1, 0, 1, 1, 1.0]), np.random.default_rng(0))
    assert lo < 0.75 < hi
