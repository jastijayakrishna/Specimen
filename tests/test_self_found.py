"""Tests of stage I, the robot's own search for a response. Run from the repo root with python -m pytest -q."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot import core
from robot.core import response, steps
from robot.recovery import self_found
from robot.recovery.practice import saved
from robot.recovery.run import stage2_alarm
from robot.recovery.self_found import BOX, CONFIRM, SEARCH, finalist, population, practise, practised, verdict
from robot.walker import Walker


@pytest.mark.parametrize("body", ["g1", "h1"])
def test_stage_i_long_watch_does_not_change_next_run(body: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    horizons: list[int | None] = []
    monkeypatch.setitem(self_found.ROBOTS, body, (tmp_path, 0, {}, {1.0: ([1.0], 10)}))
    monkeypatch.setattr(self_found, "Walker", lambda robot: None)
    monkeypatch.setattr(self_found, "alarm_of", lambda robot: (None, None))
    monkeypatch.setattr(self_found, "found", lambda *args: {"knobs": dict(zip(self_found.KNOBS, PEAK, strict=True))})

    def record_horizon(*args) -> None:
        horizons.append(args[-1])

    monkeypatch.setattr(self_found, "recorded", record_horizon)
    monkeypatch.setattr(self_found.h1, "tested", record_horizon)
    self_found.record(body, "test", 1.0, "10")
    self_found.record(body, "test", 1.0)
    assert horizons == [500, None] and core.SHORT_WATCH == 250


NOTHING, PEAK = 0.57, np.array([0.5, 0.5, 2.0, 1.5, 1.0, 0.0])       # a made-up robot: its chance of no fall when it does nothing, and its best response


def practice(chance, seed: int, tries: int = SEARCH + CONFIRM, rows: np.ndarray | None = None) -> np.ndarray:
    """The tries of a practice on a made-up robot that stays up with chance(the response's knobs), or with NOTHING when it does nothing. A try's luck is fixed by its seed."""
    initial = np.empty((0, 6)) if rows is None else rows

    def outcome(trial_seed: int, strength: float, resp: int, knobs: np.ndarray) -> tuple[int, int, float]:
        return 100, 98, np.nan if np.random.default_rng(trial_seed).random() < (chance(knobs) if resp else NOTHING) else 0.5

    return np.vstack([initial, *practise(outcome, seed, (1.0, 3.0), initial, tries)])


def hill(knobs: np.ndarray) -> float:
    """No fall in 75% of tries at PEAK, falling off to 45% far from it. A point drawn from the box has 60% on average, and three in four are above NOTHING."""
    d = (knobs - PEAK) / (BOX[1] - BOX[0])
    return float(0.45 + 0.30 * np.exp(-d @ d / (2 * 0.8 ** 2)))


def test_a_response_is_the_lever_its_six_knobs_describe_and_do_nothing_is_the_lever_that_changes_nothing() -> None:
    cmd, v = np.array([0.6, 0.1, 0.2], dtype=np.float32), np.array([1.4, -0.9, 0.05])
    command, *rest = response([0.5, 1.2, 1.74, 1.3, 2.0, 0.5])
    np.testing.assert_allclose(command(cmd, v), [0.7, -1, 0], rtol=1e-6)           # half the forward part; 1.2 x the sideways part, clipped at 1 as every command is
    assert rest == [17, 1.3, 0.0, 100, 25] and command(cmd, v).dtype == np.float32      # the clock moves in tenths, hold and easing in control steps
    assert response(BOX[1])[1:] == (25, 2.0, 0.0, 150, 50) and response(BOX[0])[1:] == (10, 1.0, 0.0, 25)
    short = response([1.0, 1.0, 1.0, 1.0, 0.5, 0.009])                                      # easing of less than half a control step is none
    assert short[1:] == (10, 1.0, 0.0, 25) and sum(1 for _ in steps(SimpleNamespace(walker=SimpleNamespace(), step=lambda **_: None), short, v, cmd)) == 250
    nothing = response(np.full(6, np.nan))
    assert nothing[0](cmd, v) is cmd and nothing[1:] == (10, 1.0, 0.0, 50)


def test_the_search_starts_from_16_points_of_the_box_and_every_250_tries_replaces_the_worse_half_by_changed_copies_of_the_better() -> None:
    # 250 tries: do nothing 10 times, each of the 16 responses 15 times; response j stayed up in j - 1 of them, so 9 to 16 are the better half
    rows = np.array([[0, 2.0, j, 100, 98, np.nan if n < j - 1 else 0.5] for j in range(1, 17) for n in range(15)] + [[0, 2.0, 0, 100, 98, np.nan]] * 10)
    first, alive = population(rows[:249], 7)
    assert first.shape == (17, 6) and np.isnan(first[0]).all() and alive.tolist() == list(range(1, 17))
    assert (first[1:] >= BOX[0]).all() and (first[1:] <= BOX[1]).all() and len(np.unique(first[1:])) == 96
    assert not np.array_equal(first, population(rows[:0], 8)[0], equal_nan=True) and np.array_equal(first, population(rows[:0], 7)[0], equal_nan=True)
    knobs, alive = population(rows, 7)
    assert np.array_equal(knobs[:17], first, equal_nan=True) and alive.tolist() == [16, 15, 14, 13, 12, 11, 10, 9, *range(17, 25)]
    moved = (knobs[17:] - knobs[16:8:-1]) / (BOX[1] - BOX[0])                       # each copy against the response it came from, in shares of the knob's range
    assert knobs.shape == (25, 6) and (knobs[17:] >= BOX[0]).all() and (knobs[17:] <= BOX[1]).all()
    assert 0.04 < np.abs(moved).mean() < 0.1 and np.abs(moved).max() < 0.4 and (moved != 0).mean() > 0.8        # a step of about a tenth; some knobs stop at the box's edge
    later = np.vstack([rows] * 8)
    assert len(population(later[:1499], 7)[0]) == len(population(later, 7)[0]) == 17 + 5 * 8        # no change at the search's end, nor in the confirmation


def test_the_finalist_has_the_highest_5th_percentile_among_responses_tried_40_times_and_is_never_do_nothing() -> None:
    tries, up = np.array([300, 39, 40, 200, 60, 0]), np.array([290, 39, 36, 150, 45, 0])
    assert finalist(tries, up) == 2                     # 36 of 40: surely above 0.79. Not do nothing, and not the response that stayed up 39 times of 39
    up[2] = 30
    assert finalist(tries, up) == 3                     # 30 of 40 is surely above 0.62 only; 150 of 200 above 0.70
    assert finalist(np.array([300, 39, 39]), np.array([290, 39, 30])) == 0         # nothing tried enough: no finalist


def test_a_practice_searches_with_every_fifth_try_given_to_do_nothing_and_then_alternates_its_finalist_with_do_nothing() -> None:
    rows = practice(hill, 3)
    assert rows.shape == (2000, 6) and rows[:, 0].tolist() == list(range(3, 2003))
    assert np.array_equal(rows[:, 1], np.random.default_rng([3, 3]).uniform(1.0, 3.0, 2000))
    assert not rows[4:SEARCH:5, 2].any() and 300 <= (rows[:SEARCH, 2] == 0).sum() < 600
    for start in range(0, SEARCH, 250):                 # between two changes only do nothing and the 16 responses in play are tried
        assert len(set(rows[start:start + 250, 2])) > 12 and set(rows[start:start + 250, 2]) <= {0, *population(rows[:start], 3)[1]}
    said = verdict(rows, 3)
    tries, up = said["no_fall_of_tries_in_search"]["finalist"][::-1], said["no_fall_of_tries_in_confirmation"]
    final = rows[SEARCH, 2]
    assert final > 0 and (rows[SEARCH::2, 2] == final).all() and not rows[SEARCH + 1::2, 2].any()
    assert tries == [(rows[:SEARCH, 2] == final).sum(), ((rows[:SEARCH, 2] == final) & np.isnan(rows[:SEARCH, 5])).sum()] and tries[0] >= 40
    assert up == {"finalist": [np.isnan(rows[SEARCH::2, 5]).sum(), 250], "do_nothing": [np.isnan(rows[SEARCH + 1::2, 5]).sum(), 250]}
    np.testing.assert_array_equal(list(said["knobs"].values()), population(rows, 3)[0][int(final)])


def test_the_finalist_is_adopted_only_if_fishers_test_on_the_confirmation_tries_says_it_falls_less_than_do_nothing() -> None:
    search = np.array([[0, 2.0, 1 + n % 16, 100, 98, np.nan] for n in range(SEARCH)])

    def confirmation(falls: int) -> np.ndarray:                             # the finalist, response 1, falls in `falls` of its 250 tries and do nothing in 125 of its 250; three tries with no alarm teach nothing
        return np.array([[0, 2.0, 1 - n % 2, 100, 98, 0.5 if n // 2 < (125 if n % 2 else falls) else np.nan] for n in range(CONFIRM)] + [[0, 2.0, 1, -1, 98, np.nan]] * 3)

    said = verdict(np.vstack([search, confirmation(105)]), 0)
    assert said["no_fall_of_tries_in_confirmation"] == {"finalist": [145, 250], "do_nothing": [125, 250]}
    assert said["adopted"] and round(said["fisher_p"], 4) == 0.0441
    said = verdict(np.vstack([search, confirmation(106)]), 0)
    assert not said["adopted"] and round(said["fisher_p"], 4) == 0.0531
    assert not verdict(np.vstack([search, confirmation(160)]), 0)["adopted"]        # more falls than do nothing: never adopted


@pytest.mark.slow
def test_a_response_truly_better_than_do_nothing_is_found_and_adopted_in_most_made_up_practices() -> None:
    said = [verdict(practice(hill, seed), seed) for seed in range(0, 60_000, 2_000)]
    good = [s["adopted"] and hill(np.array(list(s["knobs"].values()))) > NOTHING + 0.05 for s in said]
    assert sum(good) > 15 and sum(s["adopted"] for s in said) - sum(good) <= 1          # of 30


@pytest.mark.slow
def test_when_no_response_differs_from_do_nothing_one_is_adopted_in_at_most_about_5_percent_of_made_up_practices() -> None:
    wrong = sum(verdict(practice(lambda knobs: NOTHING, seed), seed)["adopted"] for seed in range(0, 600_000, 2_000))
    assert wrong <= 15                                   # of 300


@pytest.mark.sim
def test_a_practice_stopped_and_started_again_is_the_practice_run_in_one_go(tmp_path: Path) -> None:
    one_go, stopped = practice(hill, 5), np.empty((0, 6))
    for tries in (100, 250, 251, 900, 1499, 1500, 1501, 1777, 2000):
        stopped = practice(hill, 5, tries, stopped)
    assert np.array_equal(stopped, one_go, equal_nan=True)
    walker, (expected, threshold) = Walker(), stage2_alarm()          # and on the simulator, through the saved file
    for name, stops in (("one_go.csv", (3,)), ("stopped.csv", (1, 3))):
        for tries in stops:
            practised(walker, tmp_path / name, 95_000, (1.0, 3.0), expected, threshold, tries)
    rows = saved(tmp_path / "one_go.csv")
    assert (tmp_path / "stopped.csv").read_text(encoding="utf-8") == (tmp_path / "one_go.csv").read_text(encoding="utf-8")
    assert rows.shape == (3, 6) and rows[:, 0].tolist() == [95_000, 95_001, 95_002] and set(rows[:, 2]) <= set(range(17)) and (rows[:, 3] > rows[:, 4]).all()
