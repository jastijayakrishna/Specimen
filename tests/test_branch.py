"""Tests of branching and of the learned decision. Run from the repo root with python -m pytest -q."""

import numpy as np
import pytest

from robot.recovery.alarm import first_alarm
from robot.recovery.branch import CORRECTIONS, LOGGED, alarm_state, matrix
from robot.recovery.run import scores, stage2_alarm
from robot.walker import CTRL_HZ, Walker, episode, fallen


def test_each_correction_gives_the_command_written_in_the_notes() -> None:
    cmd, velocity = np.array([0.6, 0.1, 0.2], dtype=np.float32), np.array([1.4, -0.3, 0.05])
    held = {name: correct(cmd, velocity) for name, correct in CORRECTIONS.items()}
    assert list(held) == ["carry_on", "stop", "go_with_it", "turn_into_it"]
    np.testing.assert_allclose(held["carry_on"], cmd)
    np.testing.assert_allclose(held["stop"], [0, 0, 0])
    np.testing.assert_allclose(held["go_with_it"], [1, -0.3, 0])
    np.testing.assert_allclose(held["turn_into_it"], [0.6, 0.1, np.arctan2(-0.3, 1.4)], rtol=1e-6)
    assert all(h.dtype == np.float32 for h in held.values())


@pytest.mark.sim
@pytest.mark.parametrize("seed, falls", [(0, True), (1, False)])
def test_the_carry_on_branch_of_an_alarm_state_ends_as_the_original_run_does(seed: int, falls: bool) -> None:
    walker, (expected, threshold) = Walker(), stage2_alarm()
    original = episode(walker, seed, "push", 2.0)
    log = {k: original[k][None] for k in LOGGED}
    alarm = first_alarm(scores(log, expected)["mismatch"][0], threshold["mismatch"])
    assert alarm is not None
    state = alarm_state(walker, seed, "push", 2.0, expected, threshold)
    assert state is not None
    fell = fallen(original["height"], original["tilt"])[alarm + 1:alarm + 1 + 5 * CTRL_HZ]
    assert state["alarm_row"] == alarm and fell.any() == falls
    assert np.isnan(state["fall_s"][0]) if not falls else state["fall_s"][0] == (fell.argmax() + 1) / CTRL_HZ
    assert state["x"].shape == (51,) and state["x"][-5] > threshold["mismatch"]


def test_the_matrix_counts_falls_help_and_harm_against_carry_on() -> None:
    #                carry on, stop, go with it, turn into it
    fell = np.array([
        [True, True, False, True],         # only going with it saves this one
        [True, True, True, True],          # nothing does
        [False, True, False, False],       # stopping throws away a recovery
        [False, False, False, False],
    ])
    m = matrix(fell)

    def count(entry: dict) -> tuple[int, int]:
        return entry["count"], entry["of"]

    assert [count(m["falls"][name]) for name in CORRECTIONS] == [(2, 4), (3, 4), (1, 4), (2, 4)]
    assert count(m["helps"]["go_with_it"]) == (1, 4) and count(m["helps"]["stop"]) == (0, 4)
    assert count(m["harms"]["stop"]) == (1, 4) and count(m["harms"]["go_with_it"]) == (0, 4)
    assert count(m["best_is_not_carry_on"]) == (1, 4) and count(m["oracle_falls"]) == (1, 4)
    assert count(m["a_correction_changes_the_outcome"]) == (2, 4)
