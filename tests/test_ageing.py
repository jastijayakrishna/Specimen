"""The ageing robot: it reads its own wear right, its correction gives back what wear took, and its push runs are the study's own."""

from types import SimpleNamespace

import numpy as np

from robot import ageing as ag
from robot import stethoscope as st
from robot.core import alarm, knob, lever, realistic_walker, respond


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


def test_a_push_run_falls_as_the_study_s_alarm_and_response_do() -> None:
    walker, gyro = realistic_walker("g1")
    healthy = {"kind": "healthy", "joint": None}
    seen = set()
    for seed in range(43_900_000, 43_900_006):
        stopped = alarm(walker, gyro, seed, st.STRENGTH)
        fell, fired = ag.pushed(("g1", healthy, None, True, seed))
        assert fired == (stopped is not None)
        if stopped is not None:
            assert fell == (respond(stopped, knob("g1")) is not None)
            assert ag.pushed(("g1", healthy, None, False, seed))[0] == (respond(stopped, lever()) is not None)
        seen.add((fell, fired))
    assert any(fired for _, fired in seen)


def test_the_fleet_s_correction_is_as_strong_as_its_robots_own_are_on_average() -> None:
    lives = [{"self": [{"age": 0.5, "loss": [9.0], "friction": [9.0]}, {"age": 1.0, "loss": [loss], "friction": [friction]}]} for loss, friction in ((0.3, 4.0), (-0.1, 0.0))]
    assert ag.fleet_reading(lives, 1.0) == ag.Correction((0.15,), (2.0,))       # a reading below zero corrects nothing, so it counts as none
