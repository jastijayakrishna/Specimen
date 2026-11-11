"""What the arm does after an alarm, for the control mode pd_joint_delta_pos only.

An arm action of 1 puts the joint's target 0.1 rad beyond where the joint is now (not beyond the last target).
Each fix yields one action per control step from the robot's own joint readings, with the gripper open.
"""
import numpy as np

RAD_PER_ACTION = 0.1
LIFT_M, LIFT_STEP_M, LIFT_STEPS = 0.10, 0.02, 15
HOME_NEAR_RAD, HOME_STEPS = 0.02, 40


def _action(dq):
    return np.append(np.clip(dq / RAD_PER_ACTION, -1, 1), 1).astype(np.float32)


def carry_on(rec, model):
    return iter(())


def lift(rec, model):
    """Hand straight up without turning, steering on the height the arm model gives for the joint readings."""
    for i in range(LIFT_STEPS):
        q = rec.rows["q"][-1][None]
        z = model.fk(q)["tcp_pos"][0, 2]
        if i == 0:
            goal = z + LIFT_M
        yield _action(np.linalg.pinv(model.jacobian(q)[0])[:, 2] * min(LIFT_STEP_M, goal - z))


def home(rec, model):
    """Arm joints back to the run's first reading."""
    for _ in range(HOME_STEPS):
        dq = rec.rows["q"][0][:7] - rec.rows["q"][-1][:7]
        if np.abs(dq).max() < HOME_NEAR_RAD:
            return
        yield _action(dq)


FIXES = {"carry on": carry_on, "lift": lift, "home": home}
