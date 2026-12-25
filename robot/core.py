"""What every experiment shares: the walker with realistic sensors, its gyro alarm, and its push-recovery reflex.

The reflex is a response held from an alarm: a command function, a gait-clock pace, a torque factor, a hold and an ease back. It and the
sensor settings were found by an earlier study (branch recovery-study) and are read from results/walker-settings.json.
"""

from collections.abc import Callable, Iterator
from math import isnan
from typing import Any

import numpy as np

from robot.checkpoint import read_json
from robot.paths import RESULTS
from robot.walker import CTRL_HZ, DECIMATION, PUSH_S, SECONDS, Episode, Walker

SETTINGS = read_json(RESULTS / "walker-settings.json")
HORIZON = SECONDS * CTRL_HZ         # rows of a run
WINDOW, PERSIST = 10, 3             # rows: the gyro alarm reads a mean over 0.2 s, and fires when 3 in a row are above its threshold
START = PUSH_S[0] * CTRL_HZ         # no alarm before 2 s, while the robot settles from its start in the air


def with_it(gain: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The command becomes gain x the pelvis velocity (forward, sideways), no turn. Training drew commands from -1 to 1."""
    return lambda v: np.array([*np.clip(gain * v[:2], -1.0, 1.0), 0.0], dtype=np.float32)


def knob(robot: str) -> tuple[Any, ...]:
    """The recovery reflex of `robot`: the command from the velocity felt, the clock's pace, the torque factor, rows held, rows of easing back."""
    k = SETTINGS[robot]["reflex"]
    return with_it(np.array([k["forward"], k["sideways"]])), round(k["clock"] * DECIMATION), k["torques"], round(k["hold_s"] * CTRL_HZ), round(k["ease_s"] * CTRL_HZ)


def steps(run: Episode, reflex: tuple[Any, ...], v: np.ndarray, cmd: np.ndarray, horizon: int) -> Iterator[dict[str, Any]]:
    """The run's next `horizon` rows with the reflex held, then let go in a straight line. v: the velocity felt at the alarm; cmd: the run's own
    command, which returns when the reflex is let go."""
    command, tempo, stiffness, hold, ease = reflex
    walker, normal, held = run.walker, (cmd, DECIMATION, 1.0), (command(v), tempo, stiffness)
    for row in range(horizon):
        on = 1 if row < hold else max(0, 1 - (row - hold + 1) / ease)          # how much of the reflex is on
        walker.cmd, walker.tempo, walker.stiffness = (held if on else normal) if on in (0, 1) else [n + on * (h - n) for h, n in zip(held, normal, strict=True)]
        yield run.step(observe=False)


def tracking_error(walker: Walker, command: np.ndarray) -> float:
    """How far the pelvis velocity (forward, sideways, in its own frame) is from the command now, m/s."""
    base_velocity = walker.data.xmat[1].reshape(3, 3).T @ walker.data.qvel[:3]
    return float(np.linalg.norm(base_velocity[:2] - command[:2]))


def realistic_walker(robot: str) -> tuple[Walker, float]:
    """A walker with full training noise and estimated contact, and its calibrated gyro threshold."""
    walker = Walker(robot, noise=1)
    walker.estimate_contact(**SETTINGS[robot]["contact"])
    return walker, SETTINGS[robot]["gyro"]


class GyroAlarm:
    """Fires when the mean tilt rate over WINDOW rows has been above the threshold for PERSIST rows in a row; a missing reading counts as above."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.rates: list[float] = []
        self.means: list[float] = []

    def fires(self, row: dict[str, Any]) -> bool:
        self.rates.append(float(np.linalg.norm(np.asarray(row["gyro"][:2], float))))
        self.means.append(float(np.mean(self.rates[-WINDOW:])) if len(self.rates) > START else -np.inf)
        return min(np.inf if isnan(m) else m for m in self.means[-PERSIST:]) > self.threshold
