"""Realistic motors do what their maker says, and the repaired robot reads and corrects friction that grows with load."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robot import ageing as ag
from robot import ageing_motors as am
from robot import sensing, simulated
from robot.motors import BAND, BATTERY, LATE, LINE, LOAD, NOISE, STICKS, Motors


def robot(asked: list[float], speed: list[float], time: float = 1.0) -> SimpleNamespace:
    n = len(asked)
    data = SimpleNamespace(ctrl=np.array(asked), qvel=np.r_[np.zeros(6), speed], qfrc_actuator=np.zeros(6 + n), time=time)
    model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002), dof_frictionloss=np.r_[np.zeros(6), np.ones(n)], jnt_bodyid=np.arange(1 + n))
    return SimpleNamespace(data=data, model=model, legs=n, torque_limit=np.array([[-500.0, 500.0]] * (1 + n)))


def test_a_motor_lags_loses_its_torque_with_speed_and_rubs_harder_under_load_and_at_rest() -> None:
    held: dict[int, float] = {}
    given: list[np.ndarray] = []
    engine: Any = SimpleNamespace(brake=lambda m, friction: held.update(enumerate(friction, 1)), advance=lambda m, d: given.append(d.ctrl.copy()))
    none, half = LINE["h1"][1][0] * BATTERY, (LINE["h1"][0][0] + LINE["h1"][1][0]) / 2 * BATTERY
    asked = [1000.0] * 3 + [10.0] * 2 + [1000.0] + [10.0] * 4
    w = robot(asked, [1e-9, none, -none, 5.0, 5.0, half] + [5.0] * 4)
    motors = Motors(engine, "h1", [10.0] * 10)
    w.data.time = 0
    motors(w.model, w.data)
    assert np.isclose(given[0][3], 10 * (1 - np.exp(-2 * np.pi * BAND * 0.002)))
    assert held == {}                                                              # the engine has no joints before its first step
    w.data.time, w.data.qfrc_actuator[6:] = 1.0, 30.0
    motors(w.model, w.data)
    assert given[1][:3].tolist() == [150.0, 0.0, 182.8]                            # hardly moving: all of it; at the no-load speed: none to drive, all to brake
    assert np.isclose(given[1][5], 75.0)                                            # halfway between full and no torque: half
    assert np.allclose([held[1], held[4]], [(1 + 2 * LOAD) * STICKS, 1 + 2 * LOAD])      # three times the quiet torque
    assert w.data.ctrl.tolist() == asked                            # the robot sees what it asked for


def test_the_speed_comes_late_and_a_new_run_starts_afresh() -> None:
    felt: list[float] = []
    late, w = am.Late(SimpleNamespace(act=lambda w, speed: felt.append(speed[0]))), robot([0.0], [0.0])          # type: ignore[arg-type]
    for k in (0, 1, 2, 3, 4, 0):
        w.data.time, w.data.qvel[6] = 0.002 * k, 100.0 * k
        late(w)
    noise = np.abs(np.array(felt) - [0, 0, 0, 100 * (3 - LATE), 100 * (4 - LATE), 0])
    assert noise.max() < 0.3 and 0.8 * NOISE < np.abs(am.NOISE).max() <= NOISE and noise.min() > 0


def test_each_arm_has_its_own_correction_and_the_same_pushes(monkeypatch: Any) -> None:
    assert [type(z.correction) if z else None for z in (am.correction(arm, [0.1], [1.0], 0.3, [10.0]) for arm in am.ARMS)] == [None, ag.Correction, am.Repaired]
    given: list[Any] = []
    monkeypatch.setattr(ag, "pushed", lambda task: given.append((task[0], task[1], task[3], task[4])) or (0, False))
    for arm in am.ARMS:
        am.tried(("g1", {"motors": True}, am.correction(arm, [0.1], [1.0], 0.3, [10.0])))
    assert given[: ag.PUSHES] == given[ag.PUSHES : 2 * ag.PUSHES] == given[2 * ag.PUSHES :] and len({x[3] for x in given}) == ag.PUSHES


@pytest.mark.sim
def test_a_robot_with_realistic_motors_really_has_them_and_reads_noisier_speeds(monkeypatch: Any) -> None:
    pytest.importorskip("sapien")
    worn, noise, sensed = {"motors": True, "engine": "physx"}, [], sensing.sensed
    assert isinstance(simulated.damaged("g1", worn).advance, Motors) and not isinstance(simulated.damaged("g1", {"engine": "physx"}).advance, Motors)
    monkeypatch.setattr(sensing, "sensed", lambda *x: noise.append(x[4]) or sensed(*x))
    ag.felt("g1", worn, None, [1], simulated.quiet_torques("g1"))
    ag.felt("g1", {"engine": "physx"}, None, [1], simulated.quiet_torques("g1"))
    assert noise == [NOISE, ag.SPEED_NOISE]


def test_the_repaired_torque_is_what_the_joint_needs_after_the_friction_it_causes(monkeypatch: Any) -> None:
    monkeypatch.setattr(am, "BOOST", 0.0)
    for torque, speed in ((20.0, 9.0), (-20.0, 9.0), (20.0, -9.0)):
        w = robot([torque], [speed])
        am.Repaired((0.4,), (4.0,), 0.3, (10.0,)).act(w, np.array([speed]))
        delivered = 0.6 * w.data.ctrl[0]
        assert np.isclose(delivered - np.sign(speed) * 4.0 * (0.7 + 0.3 * abs(delivered) / 10), torque)


def test_worn_joints_and_only_they_are_driven_harder() -> None:
    w = robot([10.0, 10.0, 10.0], [0.0, 0.0, 0.0])
    am.Repaired((0.0, 0.1, 0.4), (0.0, 0.0, 0.0), 0.3, (10.0,) * 3).act(w, np.zeros(3))
    assert np.allclose(w.data.ctrl, [10, 10 * 1.075 / 0.9, 10 * 1.15 / 0.6])


def test_the_stronger_correction_drives_every_joint_harder_by_the_average_wear_and_a_new_robot_not_at_all() -> None:
    w = robot([10.0, 10.0], [0.0, 0.0])
    am.Stronger((0.0, 0.2), (0.0, 0.0), 0.3, (10.0,) * 2).act(w, np.zeros(2))
    assert np.allclose(w.data.ctrl, [10 * 1.25, 10 * 1.25 / 0.8])
    new, z = robot([10.0], [0.0]), am.correction("stronger", [0.0], [0.0], 0.3, [10.0])
    assert z is not None and isinstance(z.correction, am.Stronger)
    z.correction.act(new, np.zeros(1))
    assert new.data.ctrl[0] == 10


def test_a_reader_that_knows_of_the_load_tells_its_friction_from_weakness_and_the_first_walks_give_the_share() -> None:
    rng = np.random.default_rng(0)

    def walks(loss: float, friction: float) -> dict[str, np.ndarray]:
        way = rng.choice([-1.0, 1.0], (4000, 1))
        asked = rng.normal(0, 1.5, (4000, 1)) + 0.7 * way                          # the motor mostly drives
        return {"asked": asked, "way": way, "free": np.ones((4000, 1), bool), "missing": -loss * asked - friction * way * (0.7 + 0.3 * np.abs(asked)) + rng.normal(0, 0.02, (4000, 1))}

    x, y = walks(0.0, 0.2), walks(0.1, 1.5)
    assert np.isclose(am.SHARES[np.argmin(am.misfit(x))], 0.3, atol=0.051)
    knowing, published = (ag.read(y, new := ag.read(x, None, None, s), new, s) for s in (0.3, 0.0))
    assert np.allclose([knowing["loss"][0], knowing["friction"][0]], [0.1, 1.5], atol=0.02)
    assert published["loss"][0] > 0.2
