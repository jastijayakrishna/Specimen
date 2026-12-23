"""The rivals that read nothing do what a control engineer would mean by them."""

from types import SimpleNamespace

import numpy as np

from robot.ageing_rivals import Integral, Stiffer


def joint(torque: float, gap: float) -> SimpleNamespace:
    data = SimpleNamespace(ctrl=np.array([torque]), qpos=np.zeros(8), time=0.0)
    return SimpleNamespace(data=data, legs=1, torque_limit=np.array([[0, 0], [-10.0, 10.0]]), kp=np.array([20.0]), target=np.array([gap]), model=SimpleNamespace(opt=SimpleNamespace(timestep=0.002)))


def test_a_stiffer_joint_pulls_harder_up_to_its_limit() -> None:
    for torque, given in ((4.0, 6.0), (-8.0, -10.0)):
        w = joint(torque, 0.0)
        Stiffer(1.5)(w)
        assert w.data.ctrl[0] == given


def test_the_integral_builds_up_against_a_lasting_gap_forgets_stays_in_bounds_and_starts_afresh_with_a_run() -> None:
    term, w = Integral(gain=2.0, memory=0.5), joint(0.0, 0.1)
    for k in range(5000):
        w.data.ctrl[0], w.data.time = 1.0, 0.002 * k
        term(w)
    assert np.isclose(w.data.ctrl[0], 1.0 + 2.0 * 20.0 * 0.1 * 0.5, rtol=1e-3)        # settled: torque + gain x kp x gap x memory
    w.data.ctrl[0], w.data.time = 1.0, 0.0
    term(w)
    assert np.isclose(w.data.ctrl[0], 1.0 + 2.0 * 20.0 * 0.1 * 0.002)
    w.target[0] = 100.0
    for k in range(1, 2000):
        w.data.ctrl[0], w.data.time = 1.0, 0.002 * k
        term(w)
        assert w.data.ctrl[0] <= 10.0
