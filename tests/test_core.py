from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from robot.core import CTRL_HZ, MOVE_LIMIT, START, GyroAlarm, offset
from robot.stats import bootstrap_ci
from robot.twin import danger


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


@pytest.mark.parametrize(("sensed", "value"), [(0, 0.2), (1, 0.03), (2, 0.4), (5, 0.5), (8, 0.6), (11, 0.2), (12, np.sin(0.4 * np.pi)), (13, np.cos(0.4 * np.pi))])
def test_a_learned_move_reads_angle_speed_gyro_gravity_velocity_and_the_time_since_the_alarm(sensed: int, value: float) -> None:
    row: dict[str, Any] = {"q": np.array([1.2]), "qd": np.array([0.3]), "gyro": np.full(3, 0.4), "gravity": np.full(3, 0.5), "felt_v": np.full(3, 0.6)}
    layers = [np.eye(14)[[sensed]], np.array([0.1]), np.array([[2.0]]), np.array([-0.3])]
    moved = offset(layers, row, cast(Any, SimpleNamespace(default=np.array([1.0]))), CTRL_HZ // 5)
    assert np.allclose(moved, MOVE_LIMIT * np.tanh(2 * np.tanh(value + 0.1) - 0.3))


def test_danger_needs_ten_points_and_a_sign_flip_p_below_five_percent() -> None:
    """Falls on every one of n pushes that never topple a healthy robot: all signs agree in 2 of the 2^n flips, and the robot itself counts as one more."""
    for n, dangerous in ((5, False), (6, True)):                                       # p = 3/33 and 3/65
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).reshape(n, -1).T
        assert danger([1] * n, np.zeros(n), signs) == (1.0, dangerous)
