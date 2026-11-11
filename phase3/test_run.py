import numpy as np

from phase3.run import judged


def felt(width_m, closed=True, force_n=1.0, rows=400):
    noise = np.random.default_rng(0).normal(0, 0.0005, rows)                # the gripper's reading noise at the nominal level
    force = np.zeros((rows, 6))
    force[:, 0] = force_n
    return {"width": width_m + noise, "close_cmd": np.full(rows, closed), "force": force}


def test_the_robot_judges_a_run_by_what_its_gripper_and_hand_felt():
    assert judged(felt(0.04), 400, 100, 10.0) == (True, False)              # closed on a 4 cm object, gently
    assert judged(felt(0.0), 400, 100, 10.0) == (False, False)              # closed on nothing
    assert judged(felt(0.04, closed=False), 400, 100, 10.0) == (False, False)
    assert judged(felt(0.04, force_n=30.0), 400, 100, 10.0) == (True, True)


def test_only_force_after_the_alarm_counts_as_hard_contact():
    s = felt(0.04)
    s["force"][50, 0] = 30.0
    assert judged(s, 400, 100, 10.0) == (True, False)
