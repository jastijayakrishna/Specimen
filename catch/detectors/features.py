"""Causal feature windows for the two Catch networks. Row t uses rows <= t only."""
import numpy as np

from catch.sense.errors import lag
from catch.world import SIM_DT

FORCE_N, TORQUE_NM, WIDTH_M, TIP_N = 5.0, 2.0, 0.04, 10.0    # rough scales, to keep inputs near 1
FEEL_OFFSETS = (0, 4, 8, 12, 16)          # the last 0.2 s
COMMAND_OFFSETS = (0, 10, 20, 30, 40)     # the last 0.5 s


def _window(x, offsets):
    return np.concatenate([lag(x, o) for o in offsets], axis=1)


def feel_features(s, use_arm=True, use_tips=False, use_torque=True):
    """What the robot feels: force at the hand, joint torques, gripper width, grasped flag."""
    cols = [s["width"][:, None] / WIDTH_M, s["grasped"][:, None].astype(float)]
    if use_arm:
        cols.append(np.clip(s["force"] / FORCE_N, -10, 10))
        if use_torque:
            cols.append(np.clip(s["tau_ext"] / TORQUE_NM, -10, 10))
    if use_tips:
        cols.append(np.clip(s["tips"] / TIP_N, 0, 10))
    return _window(np.concatenate(cols, axis=1), FEEL_OFFSETS)


def command_features(s):
    """What the robot told itself to do: hand velocity and height, gripper command and its age."""
    pos = s["cmd_pos"]
    vel = (pos - lag(pos, 5)) / (5 * SIM_DT)
    close = s["close_cmd"].astype(float)
    age = np.zeros(len(close))
    for t in range(1, len(close)):
        age[t] = 0.0 if close[t] != close[t - 1] else age[t - 1] + SIM_DT
    x = np.concatenate([vel, pos[:, 2:3], close[:, None], np.clip(age, 0, 2.0)[:, None] / 2.0], axis=1)
    return _window(x, COMMAND_OFFSETS)
