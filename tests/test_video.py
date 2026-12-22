"""Tests of the video's choice of clips. Run from the repo root with python -m pytest -q."""

import numpy as np

from robot.recovery.video import chosen


def test_the_clips_chosen_are_the_first_seeds_of_each_kind_in_the_order_the_sets_are_given() -> None:
    nan = np.nan
    middle = {
        "seed": np.arange(100, 106),
        "mishap_row": np.full(6, 200),
        "alarm_row": np.array([190, 202, 202, 202, 202, 202]),
        "fall_s": np.array([[1.0, 9, nan], [1.2, 9, nan], [nan, 9, nan], [3.8, 9, 0.9], [nan, 9, 2.0], [0.8, 9, 1.1]]),
    }      # doing nothing, another lever, the response
    weaker = {
        "seed": np.arange(200, 202),
        "mishap_row": np.full(2, 150),
        "alarm_row": np.full(2, 152),
        "fall_s": np.array([[0.5, 9, nan], [0.6, 9, nan]]),
    }
    clips = chosen([middle, weaker], 2)
    assert {kind: [int(row["seed"]) for row in rows] for kind, rows in clips.items()} == {"a": [101, 200], "b": [102], "c": [105], "d": [104]}
    # seed 100 is left out because its alarm came before the push, and seed 103 because a fall 3.8 s after the alarm would not be seen
    assert clips["a"][1]["alarm_row"] == 152 and np.array_equal(clips["c"][0]["fall_s"], [0.8, 9, 1.1])
