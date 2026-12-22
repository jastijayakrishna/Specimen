"""Tests of stage G, practice with one try per alarm. Run from the repo root with python -m pytest -q."""

from pathlib import Path

import numpy as np
import pytest

from robot.recovery.practice import ARMS, pick, practise, proven, saved, tally
from robot.recovery.run import stage2_alarm
from robot.walker import Walker


def made_up_practice(chances: list[float] | np.ndarray, rng: np.random.Generator, control: int = 0, runs: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """The tries and no-fall counts of a practice in which each lever keeps the robot up with its given chance."""
    tries, up = np.zeros(len(chances), dtype=int), np.zeros(len(chances), dtype=int)
    for run in range(runs):
        lever = pick(run, tries, up, rng, control)
        tries[lever] += 1
        up[lever] += int(rng.random() < chances[lever])
    return tries, up


def test_the_tally_counts_each_lever_s_tries_and_no_falls_and_leaves_out_runs_with_no_alarm() -> None:
    rows = np.array([
        [7, 1.5, 2, 130, 128, np.nan],
        [8, 2.5, 2, 204, 201, 0.84],
        [9, 1.2, 0, 301, 298, np.nan],
        [10, 1.1, 5, -1, 250, np.nan],
        [11, 2.9, 0, 152, 150, 1.3],
    ])       # seed, strength, lever, alarm row, push row, seconds to the fall
    tries, up = tally(rows)
    assert tries.tolist() == [2, 0, 2, 0, 0, 0, 0, 0] and up.tolist() == [1, 0, 1, 0, 0, 0, 0, 0] and len(ARMS) == 8 and ARMS[0] == "carry_on"
    assert not tally(np.empty((0, 6)))[0].any()


def test_the_sampler_tries_every_lever_while_nothing_is_known_and_then_mostly_the_one_that_keeps_the_robot_up() -> None:
    rng, nothing = np.random.default_rng(0), np.zeros(8, dtype=int)
    assert {pick(run, nothing, nothing, rng) for run in range(200)} == set(range(8))
    tries, _ = made_up_practice([0.5, 0.5, 0.5, 0.8, 0.5, 0.5, 0.5, 0.5], rng)
    assert tries.sum() == 1500 and tries[3] > 1000 and tries.min() > 0 and tries[0] < 150       # carry on is soon left untried


def test_with_a_control_every_fifth_run_is_given_carry_on_whatever_is_known() -> None:
    rng = np.random.default_rng(0)
    tries, up = made_up_practice([0.5, 0.5, 0.5, 0.8, 0.5, 0.5, 0.5, 0.5], rng, control=5)
    assert all(pick(run, tries, up, rng, 5) == 0 for run in (4, 9, 1499)) and pick(0, tries, up, rng, 5) == 3
    assert tries.sum() == 1500 and tries[3] > 800 and tries[0] >= 300


def test_a_lever_that_truly_keeps_the_robot_up_more_often_is_proven_and_one_tried_too_little_is_not() -> None:
    rng = np.random.default_rng(0)
    assert proven(*made_up_practice([0.5, 0.5, 0.4, 0.5, 0.5, 0.65, 0.5, 0.5], rng), rng) == 5
    tries, up = np.full(8, 200), np.full(8, 100)
    up[[2, 6]], tries[6], up[4] = (130, 4), 4, 125                      # lever 6 stayed up 4 times of 4: the highest rate, on too few tries
    assert proven(tries, up, rng) == 2                                  # of the two that beat carry on, the one with the higher 5th percentile
    up[[2, 4]] = 108
    assert proven(tries, up, rng) == 0                                  # a little better is not proof: carry on


@pytest.mark.slow
@pytest.mark.parametrize("control", [0, 5])
def test_levers_no_better_than_carry_on_are_proven_in_at_most_about_5_percent_of_made_up_practices(control: int) -> None:
    rng = np.random.default_rng(0)
    wrong = sum(proven(*made_up_practice(np.full(8, 0.5), rng, control), rng) != 0 for _ in range(300))
    assert wrong <= 15


@pytest.mark.sim
def test_a_practice_stopped_and_started_again_is_the_practice_run_in_one_go(tmp_path: Path) -> None:
    walker, (expected, threshold) = Walker(), stage2_alarm()
    for name, stops in (("one_go.csv", (5,)), ("stopped.csv", (2, 3, 5))):
        for runs in stops:
            practise(walker, tmp_path / name, 90_000, (1.0, 3.0), expected, threshold, 5, runs)
    rows = saved(tmp_path / "one_go.csv")
    assert (tmp_path / "stopped.csv").read_text(encoding="utf-8") == (tmp_path / "one_go.csv").read_text(encoding="utf-8")
    assert rows[:, 0].tolist() == list(range(90_000, 90_005)) and ((rows[:, 1] >= 1) & (rows[:, 1] <= 3)).all() and len(set(rows[:, 1])) == 5
    assert rows.shape == (5, 6) and set(rows[:, 2]) <= set(range(8)) and rows[4, 2] == 0        # the fifth run is the control
