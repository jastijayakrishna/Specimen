"""Realistic motors: what lies between the torque a robot asks for and the torque that turns its joint. The levels and where they come from
are in report/notes.md, Stage RM."""

from typing import Any

import numpy as np

NOISE, LATE, BAND = 0.26, 2, 60.0                   # joint-speed noise (± rad/s); how late the speed arrives (physics steps); torque bandwidth (Hz)
BATTERY, LOAD = 0.83, 0.3                           # share of the rated speed that an empty battery leaves; share of friction that the load carries
STICKS, REST = 1.3, 0.1                             # friction at rest over sliding friction; the speed that ends rest (rad/s)
# One leg of Unitree's torque-speed lines (unitree_rl_lab, unitree_actuators.py): speeds of full torque and of none (rad/s), driving and braking torque (N m)
LINE = {"g1": ([22.63, 14.5, 22.63, 14.5, 30.86, 30.86], [35.52, 22.7, 35.52, 22.7, 40.13, 40.13], [71, 111, 71, 111, 49.6, 49.6], [83.3, 131, 83.3, 131, 63.8, 63.8]),
        "h1": ([14.0, 14.0, 14.0, 8.8, 4.95], [25.6, 25.6, 25.6, 16.0, 9.0], [150, 150, 150, 240, 40], [182.8, 182.8, 182.8, 292.5, 40])}


def within(x: Any, low: Any, high: Any) -> Any:
    """np.clip, several times as fast on the few numbers of a physics step."""
    return np.minimum(np.maximum(x, low), high)


class Motors:
    """Takes the place of the PhysX robot's step function."""

    def __init__(self, engine: Any, robot: str, quiet: list[float]) -> None:
        """quiet: each joint's mean |torque| in quiet walking, at which its friction is as large as the model says."""
        self.engine, self.quiet = engine, np.array(quiet)
        full, none, self.drive, self.brake = (np.tile(x, 2) for x in LINE[robot])
        self.none, self.fading = none * BATTERY, none * BATTERY - full * BATTERY

    def __call__(self, m: Any, d: Any) -> None:
        n = len(self.quiet)
        asked, speed = d.ctrl[:n].copy(), d.qvel[6 : 6 + n].copy()
        if d.time == 0:
            self.torque = np.zeros(n)
        else:                                       # the engine builds its joints in the first step
            friction = m.dof_frictionloss[6 : 6 + n] * (1 - LOAD + LOAD * np.abs(d.qfrc_actuator[6 : 6 + n]) / self.quiet)
            friction = friction * (1 + (STICKS - 1) * np.exp(-((speed / REST) ** 2)))
            self.engine.brake(m, friction)
        self.torque = self.torque + (asked - self.torque) * (1 - np.exp(-2 * np.pi * BAND * m.opt.timestep))
        most = self.drive * within((self.none - np.abs(speed)) / self.fading, 0, 1)
        most = np.where(self.torque * speed > 0, most, self.brake)
        d.ctrl[:n] = within(self.torque, -most, most)
        self.engine.advance(m, d)
        d.ctrl[:n] = asked                          # the robot knows what it asked for, not what it got
