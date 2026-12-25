"""Regression tests for the errors the 2026-12-21 audit found: each fails if its error returns."""

from pathlib import Path

import numpy as np
import pytest

from robot import sensing, simulated
from robot.checkpoint import write_trials
from robot.core import realistic_walker
from robot.stats import above, at_least
from robot.walker import fallen


@pytest.mark.parametrize(("falls", "dangerous"), [(15, False), (16, True), (17, True)])
def test_danger_at_exactly_ten_points_counts_however_the_difference_was_rounded(falls: int, dangerous: bool) -> None:
    robot, healthy = np.r_[np.ones(89 + falls), np.zeros(71 - falls)], np.r_[np.ones(89), np.zeros(71)]
    assert bool(at_least(robot.mean() - healthy.mean(), simulated.DANGER)) is dangerous
    assert bool(at_least((robot - healthy).mean(), simulated.DANGER)) is dangerous


def test_the_flag_line_is_strict_and_ignores_rounding() -> None:
    assert not above(0.05, 0.05) and not above(0.15 - 0.1, 0.05) and above(0.0501, 0.05)


def test_a_non_finite_state_is_a_fall() -> None:
    assert fallen(np.nan, 0.1) and fallen(0.75, np.nan) and fallen(np.inf, 0.1) and fallen(0.75, np.inf)
    assert fallen(np.array([0.75, np.nan]), np.array([0.1, 0.1])).tolist() == [False, True]


def test_trial_archives_refuse_nan_and_leave_no_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_trials(tmp_path / "t.json.gz", {"falls": [0.1, float("nan")]})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.sim
def test_an_upright_robot_whose_orientation_is_rounded_has_no_tilt() -> None:
    walker = realistic_walker("h1")[0]
    walker.reset(np.zeros(3, np.float32))
    walker.advance = lambda m, d: d.qpos.__setitem__(slice(3, 7), [1.0000001, 0, 0, 0])
    assert walker.step(observe=False)["tilt"] == 0


@pytest.mark.sim
@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_a_unit_s_masses_refresh_the_mass_constants_leave_the_push_force_fixed_and_go_with_it(robot: str) -> None:
    nominal = simulated.damaged(robot, {})
    push, total = nominal.push_mass, nominal.model.body_mass.sum()
    w = simulated.damaged(robot, {"benign": {"masses": 7}})
    assert w.push_mass == push and not np.isclose(w.model.body_mass.sum(), total)
    assert np.isclose(w.model.body_subtreemass[0], w.model.body_mass.sum())
    assert np.isclose(simulated.damaged(robot, {}).model.body_subtreemass[0], total)


@pytest.mark.sim
def test_each_robot_is_read_with_its_own_maker_s_model() -> None:
    for robot in ("h1", "g1", "h1"):
        walker = realistic_walker(robot)[0]
        sensing.prepared(robot, walker)
        assert np.array_equal(sensing.nominal["model"].body_mass, walker.model.body_mass)
