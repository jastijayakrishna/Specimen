"""The ageing robot: it reads its own wear right, its correction gives back what wear took, and every arm gets the same pushes."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robot import ageing as ag
from robot import sensing, simulated
from robot.core import HORIZON, GyroAlarm, realistic_walker
from robot.walker import Episode, fallen


def test_a_joint_reads_weakness_and_friction_apart_and_only_the_change_since_new() -> None:
    rng = np.random.default_rng(0)

    def walks(loss: float, friction: float) -> dict[str, np.ndarray]:
        asked, way = rng.normal(0, 1.5, (2000, 1)), rng.choice([-1.0, 1.0], (2000, 1))
        return {"asked": asked, "way": way, "free": np.ones((2000, 1), bool), "missing": -loss * asked - friction * way + 0.3 + rng.normal(0, 0.05, (2000, 1))}

    new = ag.read(walks(-0.04, 0.1), None, None)
    now = ag.read(walks(0.26, 0.9), new, new)
    z = ag.corrected(new, now, [10.0])
    assert np.allclose([z.loss[0], z.friction[0]], [0.30, 8.0], atol=[0.01, 0.1])
    blind = {k: v[:0] for k, v in walks(0.5, 2.0).items()}
    assert ag.read(blind, new, now)["loss"] == now["loss"]                      # no evidence: the last reading stands


@pytest.mark.sim
def test_the_reader_is_given_nothing_a_real_robot_cannot_sense(monkeypatch: pytest.MonkeyPatch) -> None:
    given, sensed = [], sensing.sensed
    monkeypatch.setattr(sensing, "sensed", lambda rec, *rest: given.append(set(rec)) or sensed(rec, *rest))
    ag.felt("h1", {}, None, [43_900_000], simulated.quiet_torques("h1"))
    assert given == [{"qpos", "qvel", "qacc", "ctrl"}]                          # by name only: felt works qacc out from qvel


@pytest.mark.sim
def test_a_push_run_falls_and_alarms_as_the_same_push_stepped_by_hand_and_the_reflex_saves_some() -> None:
    walker, gyro = realistic_walker("g1")
    falls = []
    for seed in range(43_900_000, 43_900_010):
        run, watch, fired, fell = Episode(walker, seed, simulated.STRENGTH), GyroAlarm(gyro), False, False
        for _ in range(HORIZON):
            row = run.step(observe=True)
            fell = fell or bool(fallen(row["height"], row["tilt"], walker.fall_height))
            fired = fired or (not fell and watch.fires(row))
        caught, alarmed = ag.pushed(("g1", {}, None, True, seed))
        assert (ag.pushed(("g1", {}, None, False, seed)), alarmed) == ((int(fell), False), fired)
        assert fired or caught == fell
        falls.append((int(fell), caught))
    alone, reflex = np.sum(falls, 0)
    assert reflex < alone


def test_a_correction_restores_the_torque_of_a_weak_motor_up_to_its_old_current_limit() -> None:
    walker, _ = realistic_walker("g1")
    limit = walker.torque_limit[1:13, 1]
    for asked, given in ((0.25 * limit, 0.5 * limit), (0.8 * limit, limit)):
        walker.data.ctrl[:12] = asked
        ag.Correction((0.5,) * 12, (0.0,) * 12)(walker)
        assert np.allclose(walker.data.ctrl[:12], given)


def test_a_correction_keeps_each_joint_to_its_own_limit() -> None:
    limit = np.array([[-99.0, 99.0], [-4.0, 5.0], [-2.0, 3.0]])                  # the first row is the pelvis's
    for asked, given in (([9.0, 9.0], [5.0, 3.0]), ([-9.0, -9.0], [-4.0, -2.0])):
        data = SimpleNamespace(ctrl=np.array(asked), qvel=np.zeros(8), time=0.0)
        ag.Correction((0.0, 0.0), (0.0, 0.0))(SimpleNamespace(data=data, legs=2, torque_limit=limit, model=SimpleNamespace(opt=SimpleNamespace(timestep=0.002))))
        assert data.ctrl.tolist() == given


def test_the_fleet_s_correction_is_as_strong_as_its_robots_own_are_on_average() -> None:
    lives = [{"self": [{"age": 0.5, "loss": [9.0], "friction": [9.0]}, {"age": 1.0, "loss": [loss], "friction": [friction]}]} for loss, friction in ((0.3, 4.0), (-0.1, 0.0))]
    assert ag.fleet_reading(lives, 1.0) == ag.Correction((0.15,), (2.0,))       # a reading below zero corrects nothing, so it counts as none


def test_a_moving_joint_is_helped_the_way_it_moves_by_part_of_its_friction_over_what_strength_is_left() -> None:
    limit = np.array([[-99.0, 99.0]] * 3)
    data = SimpleNamespace(ctrl=np.array([1.0, 1.0]), qvel=np.r_[np.zeros(6), 5.0, -5.0], time=0.0)
    ag.Correction((0.5, 0.5), (4.0, 4.0))(SimpleNamespace(data=data, legs=2, torque_limit=limit, model=SimpleNamespace(opt=SimpleNamespace(timestep=0.002))))
    assert np.allclose(data.ctrl, [(1 + 0.7 * 4) / 0.5, (1 - 0.7 * 4) / 0.5])
    data.ctrl[:] = 1.0
    ag.Correction((-0.5, -0.5), (-4.0, -4.0))(SimpleNamespace(data=data, legs=2, torque_limit=limit, model=SimpleNamespace(opt=SimpleNamespace(timestep=0.002))))
    assert data.ctrl.tolist() == [1.0, 1.0]                                      # a reading below zero corrects nothing


def test_the_own_arm_is_told_the_reading_and_the_perfect_arm_the_truth() -> None:
    body, checks = {"wear": {"strength": [0.4], "friction": [1.0]}}, {"self": [{"age": 0.5, "loss": [0.1], "friction": [2.0]}]}
    assert ag.correction("self", body, 0.5, [10.0], checks) == ag.Correction((0.1,), (2.0,))
    assert ag.correction("perfect", body, 0.5, [10.0], checks) == ag.Correction((0.2,), (5.0,))
    assert ag.correction("reflex", body, 0.5, [10.0], checks) is None


def test_every_arm_gets_the_same_pushes_and_its_own_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(ag, "pushed", lambda task: (seen.append(task), (0, True))[1])
    z, pushes = ag.Correction((0.1,), (2.0,)), [ag.BASE["g1"] + 10_000 + i for i in range(ag.PUSHES)]
    for arm, told, reflex in (("reflex", None, True), ("self", z, True), ("bare", z, False)):
        seen.clear()
        ag.tried(("g1", 0, {}, 1.0, arm, told))
        assert [t[4] for t in seen[: ag.PUSHES]] == pushes and all(t[2] == told and t[3] == reflex for t in seen[: ag.PUSHES])
