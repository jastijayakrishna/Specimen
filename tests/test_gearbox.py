"""Stage GB's reader on an arm made up here: it finds friction added to one joint, not what all joints share."""

import numpy as np

from robot import gearbox as gb


def arm(cycles: int, bad: int | None, shared: float = 0.0) -> list[np.ndarray]:
    """Cycles of a six-joint arm that needs gravity, inertia and friction torque; from two thirds on, one joint rubs twice as hard."""
    rng, t = np.random.default_rng(0), np.arange(2400) / 281
    turn, out = 2 * np.pi * np.arange(1, 7) / 8, []
    q, dq, ddq = np.sin(np.outer(t, turn)), turn * np.cos(np.outer(t, turn)), -(turn**2) * np.sin(np.outer(t, turn))
    for i in range(cycles):
        rub = np.full(6, 5.0 * (1 + shared * i / cycles))
        if bad is not None and i >= 2 * cycles // 3:
            rub[bad] *= 2
        torque = 20 * np.cos(q[:, [1]]) + 0.1 * ddq + 0.5 * dq + rub * np.tanh(dq / gb.SLOW) + rng.normal(0, 0.5, q.shape)
        out.append(np.c_[q, dq, ddq, torque])
    return out


def test_it_reads_the_friction_added_to_one_joint() -> None:
    read = gb.friction(arm(120, bad=4))
    assert np.allclose(read[100:].mean(0), [0, 0, 0, 0, 1, 0], atol=0.1)


def test_what_all_joints_share_raises_no_alarm_and_what_one_joint_gains_does() -> None:
    n = 120
    warm = np.outer(np.linspace(0, 1, n), np.ones(6))
    worn = warm.copy()
    worn[-6:, gb.BAD] += 0.5
    for f, found in ((warm, False), (worn, True)):
        r = gb.judged({"friction": f.tolist(), "samples": [100.0] * n})
        assert (r["found"], r["false_alarm"]) == (found, False)
    assert r["named"] == gb.BAD + 1 and r["checks_before_the_end"] == 5
