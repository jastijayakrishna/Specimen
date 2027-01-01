"""The wear layer under published controllers: its motors, its rivals and its sums. The controllers themselves are not in the repository."""

from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

from robot import brains, layer


def motors(loss: float, fix: layer.Wear, push: float = 0.0, late: int = 0, band: float = 0.0) -> tuple[layer.Motors, SimpleNamespace]:
    m = SimpleNamespace(jnt_actfrcrange=np.tile([-50.0, 50.0], (30, 1)), dof_frictionloss=np.zeros(35), nv=35)
    return layer.Motors("g1", m, np.full(12, 1 - loss), np.zeros(12), fix, 1, push, False, late, band), SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35), time=0.0)


def test_a_worn_motor_never_gives_more_than_its_share_of_the_new_limit() -> None:
    fix = np.full(12, 0.4), np.full(12, 30.0)
    for ask in (45.0, -45.0, 500.0):
        worn, d = motors(0.4, fix)
        given = worn(d, np.full(29, ask))
        assert np.allclose(np.abs(given[:12]), 0.6 * 50) and np.all(given[12:] == ask)


def test_the_right_correction_gives_what_the_controller_asked_for() -> None:
    worn, d = motors(0.4, (np.full(12, 0.4), np.zeros(12)))
    assert np.allclose(worn(d, np.full(29, 20.0)), 20.0)
    worn, d = motors(0.4, layer.NONE)
    assert np.allclose(worn(d, np.full(29, 20.0))[:12], 12.0)


def test_a_slow_motor_gives_its_torque_late_and_gradually() -> None:
    late, d = motors(0.0, layer.NONE, late=2)
    assert [late(d, np.full(29, x))[20] for x in (10.0, 20.0, 30.0, 40.0)] == [0, 0, 10, 20]
    slow, d = motors(0.0, layer.NONE, band=60.0)
    first, second = (slow(d, np.full(29, 10.0))[0] for _ in range(2))
    assert np.allclose([first, second], [10 * (1 - np.exp(-2 * np.pi * 60 * k * brains.DT)) for k in (1, 2)])


def test_the_averages_are_the_true_ones_and_a_new_robot_has_none() -> None:
    for kind, mean in layer.AVERAGE.items():
        wear = np.mean([layer.drawn(kind, np.random.default_rng(s)) for s in range(4000)], (0, 2))
        assert np.allclose(wear, mean, rtol=0.05)
    size = np.full(12, 10.0)
    assert not np.any(layer.fixes("two", 0.0, size, layer.NONE, layer.NONE)["average"])
    one = layer.fixes("two", 0.0, size, layer.NONE, layer.NONE)["one for all"]
    assert np.allclose([one[0][0], one[1][0] / 10], 0.75 * np.mean(list(layer.AVERAGE.values()), 0))


def test_the_comparisons_count_the_falls() -> None:
    trials, me = [], layer.ARMS.index("self, stiffer")
    for kind in layer.KINDS:
        for seed in range(4):
            for name in brains.BRAINS:
                falls = np.ones((4, 3, len(layer.ARMS)), int)
                falls[0] = 0
                falls[1:, :2, me] = 0                # new robots never fall; worn ones always, but for two of three pushes with their own reading
                wear = [np.random.default_rng([seed, a]).uniform(size=(2, 12)).tolist() for a in range(4)]
                trials.append({"task": [name, kind, seed], "falls": falls.tolist(), "heat": np.ones(falls.shape).tolist(), "stumbles": 1, "true": wear, "read": wear})
    r = layer.analysed(trials)
    c = r["comparisons"]
    assert c["UL1"] == {"value": 0.6667, "interval": [0.6667, 0.6667]} and c["UL6"]["value"] == 0.6667 and c["UL3"]["value"] == 0.5 and c["UL5"]["value"] == 0
    assert c["UL2"]["Unitree"]["none"] == 72 and c["UL2"]["Unitree"]["self, stiffer"] == 24
    assert all(r["met"].values()) and r["walks per number"] == 96 and r["falls in check walks"]["Unitree"] == 8
    for t in trials:
        t["falls"] = np.array(t["falls"])[..., [me, *range(1, me), 0, *range(me + 1, len(layer.ARMS))]].tolist()
    assert not any(layer.analysed(trials)["met"][k] for k in ("UL1", "UL2", "UL3", "UL4", "UL6"))


def test_a_robot_that_falls_at_once_when_new_never_corrects_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    corrected = []

    def fallen(name, body, wear, fix, seed, push=0.0, keep=False, stiffer=1.0, motors="ideal"):
        corrected.append(np.any(fix[0]) and keep)
        return True, 1.0, []

    monkeypatch.setattr(layer, "walk", fallen)
    monkeypatch.setattr(layer, "prepare", lambda *_: None)
    monkeypatch.setattr(brains, "model", lambda _: SimpleNamespace(nbody=30))
    life = layer.lived(("Unitree", "two", 0, [10.0] * 29, "4 ms late"))
    assert not any(corrected) and np.all(life["falls"]) and not np.any(life["read"]) and life["stumbles"] == len(layer.CHECKS)


def test_a_walk_raises_the_stiffness_alone_and_gets_the_motors_it_asks_for(monkeypatch: pytest.MonkeyPatch) -> None:
    met = {}

    def walked(brain, m, seconds, command, motor, *_: Any):
        met.update(kp=brain.kp, kd=brain.kd, late=len(motor.coming), share=motor.share)
        motor.steps = 1
        return None, None

    body = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body><freejoint/><geom size='1'/></body></worldbody></mujoco>")  # type: ignore[attr-defined]
    real, robot = layer.Motors, SimpleNamespace(jnt_actfrcrange=np.tile([-50.0, 50.0], (30, 1)), dof_frictionloss=np.zeros(35), nv=35)
    monkeypatch.setattr(layer, "Motors", lambda name, _, *a: real(name, robot, *a))
    monkeypatch.setattr(brains, "walk", walked)
    monkeypatch.setattr(brains, "model", lambda _: body)
    monkeypatch.setitem(brains.BRAINS, "Unitree", lambda: SimpleNamespace(robot="g1", kp=np.array([100.0]), kd=np.array([2.0])))
    new = {"mass": np.ones(2), "strength": np.ones(12), "friction": np.zeros(12)}
    for kind, (late, band, _) in layer.MOTORS.items():
        layer.walk("Unitree", new, layer.NONE, layer.NONE, 1, stiffer=1.5, motors=kind)
        assert met["kp"] == 150 and met["kd"] == 2 and met["late"] == late and (met["share"] < 1) == bool(band)


def test_the_smaller_of_two_torque_limits_holds() -> None:
    joint = "<body><joint name='{0}' {1}/><geom size='1'/></body>"
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body><freejoint/><geom size='1'/>" + joint.format("a", "actuatorfrcrange='-139 139'") + joint.format("b", "actuatorfrcrange='-50 50'") + joint.format("c", "")  # type: ignore[attr-defined]
                                       + "</body></worldbody><actuator><motor joint='a' ctrlrange='-88 88'/><motor joint='b' ctrlrange='-60 60'/><motor joint='c' ctrlrange='-45 45'/></actuator></mujoco>")
    assert brains.limits(m).tolist() == [88, 50, 45]
