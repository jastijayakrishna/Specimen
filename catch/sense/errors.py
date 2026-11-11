"""What the robot feels in one recorded episode, with the error model of spec 6.3.

Level k = 0 is a perfect sensor and model. Level k = 1 is the nominal assumption;
larger k scales every error. All values are stated assumptions, swept in the analysis.
Every output row uses only rows at or before it.
"""
import numpy as np

from catch.sense.observer import hand_wrench, momentum_observer
from catch.world import OBSERVER_GAIN, SIM_DT, SIM_HZ

ARM_LAG_ROWS = 1        # 10 ms
GRIPPER_LAG_ROWS = 5    # 50 ms
FULLY_CLOSED_M = 0.002  # fingers this close together hold nothing


def lag(x, rows):
    """Delay a signal by whole rows, repeating the first row."""
    if rows == 0:
        return x
    return np.concatenate([np.repeat(x[:1], min(rows, len(x)), axis=0), x[:-rows]], axis=0)


def sense(e, model, k, rng):
    """Signals a stock Franka reports, plus a fingertip force sensor for the ablation row."""
    q, qd = e["q"].astype(float), e["qd"].astype(float)
    tau = e["joint_torque"].astype(float)
    T = len(q)
    width = q[:, 7] + q[:, 8]
    tips = e["fingertip_force"].astype(float)
    used = model
    if k > 0:
        used = model.perturbed(rng, k)                                   # wrong masses and inertias
        v = qd[:, :7]
        tau = (tau + 0.2 * k * np.tanh(v / 0.01) + 0.05 * k * v          # friction the model lacks
               + rng.normal(0, 0.05 * k, (T, 7))                         # torque noise
               + np.cumsum(rng.normal(0, 0.02 * k * np.sqrt(SIM_DT), (T, 7)), axis=0))   # slow drift
        width = width + rng.normal(0, 0.0005 * k, T)
        tips = tips + rng.normal(0, 0.1 * k, tips.shape)
    est = momentum_observer(used, q, qd, tau, SIM_DT, OBSERVER_GAIN)
    force = hand_wrench(used, q, est)
    width = lag(width, GRIPPER_LAG_ROWS)

    target = e["target"].astype(float)
    close_cmd = target[:, 7] < 0.0                                       # the robot's own command
    rows_closed = np.zeros(T)
    for t in range(1, T):
        rows_closed[t] = rows_closed[t - 1] + 1 if close_cmd[t] else 0
    stopped = np.abs(width - lag(width, 10)) < 0.0005                    # fingers still for 0.1 s
    grasped = close_cmd & (rows_closed >= 0.2 * SIM_HZ) & stopped & (width > FULLY_CLOSED_M)
    return {
        "tau_ext": lag(est, ARM_LAG_ROWS), "force": lag(force, ARM_LAG_ROWS), "width": width,
        "tips": lag(tips, ARM_LAG_ROWS), "grasped": grasped, "close_cmd": close_cmd,
        "cmd_pos": model.fk(target)["tcp_pos"],                          # where the hand was told to go
        "q": lag(q[:, :7], ARM_LAG_ROWS), "target": target[:, :7],
    }
