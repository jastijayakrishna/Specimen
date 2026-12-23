"""What the stages share: a response held from an alarm, pushes by a force, and the realistic walker with its gyro alarm.

A response is a command function, a gait-clock pace, a torque factor, a crouch, a hold and an optional ease back. The walker senses as a
real robot would (full training noise, foot contact estimated from joint torque), a push is a 200 ms force, and the alarm is a gyro alarm
calibrated on quiet walks. to_alarm walks a run to that alarm; respond tries a response from there.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isnan
from typing import Any

import numpy as np

from robot.checkpoint import read_json
from robot.paths import RESULTS
from robot.walker import CTRL_HZ, DECIMATION, MISHAP_S, SECONDS, Episode, Walker, fallen

HORIZON = SECONDS * CTRL_HZ         # rows of a run
MOVE_LIMIT = 0.25                   # rad: the most a learned move offsets a joint target
WINDOW, PERSIST = 10, 3             # rows: the gyro alarm reads a mean over 0.2 s, and fires when 3 in a row are above its threshold
START = MISHAP_S[0] * CTRL_HZ       # no alarm before 2 s, while the robot settles from its start in the air
FORCE_ROWS = CTRL_HZ // 5           # a force acts for 0.2 s
MOVE_ROWS = int(1.5 * CTRL_HZ)      # learned joint moves act for 1.5 s after the alarm
KNOBS = ("forward", "sideways", "clock", "torques", "hold_s", "ease_s")
KNOB_STUDY = RESULTS / "realistic-search.json"          # per robot: the response the push-recovery study found from the gyro alarm
SENSOR_STUDY = RESULTS / "validation-fresh.json"        # per robot: the contact fit and the gyro threshold the sensor study froze


def with_it(gain: np.ndarray | float, limit: float = 1.0) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The command becomes gain x the pelvis velocity (forward, sideways), no turn. Training drew commands from -1 to 1."""
    return lambda cmd, v: np.array([*np.clip(gain * v[:2], -limit, limit), 0.0], dtype=np.float32)


def lever(
    command: Callable[[np.ndarray, np.ndarray], np.ndarray] = lambda cmd, v: cmd,
    tempo: float = 1.0,
    stiffness: float = 1.0,
    crouch: float = 0.0,
    hold_s: float = 1.0,
    ease_s: float = 0.0,
) -> tuple[Any, ...]:
    """ease_s: after its hold the lever goes back to normal in a straight line over this long. Without it the lever is let go in one step, and has no sixth part."""
    return (command, round(tempo * DECIMATION), stiffness, crouch, round(hold_s * CTRL_HZ)) + (
        (round(ease_s * CTRL_HZ),) if ease_s else ()
    )


def knob(robot: str) -> tuple[Any, ...]:
    """The six-knob recovery response the push-recovery study adopted for `robot`."""
    found = read_json(KNOB_STUDY)[robot]["practices"]["realistic_0"]["knobs"]
    forward, side, clock, torques, hold_s, ease_s = (float(found[k]) for k in KNOBS)
    return lever(with_it(np.array([forward, side])), clock, torques, hold_s=hold_s, ease_s=round(ease_s * CTRL_HZ) / CTRL_HZ)


def steps(
    run: Any,
    choice: tuple[Any, ...],
    v: np.ndarray,
    cmd: np.ndarray,
    horizon: int,
    *,
    observe: bool = True,
) -> Iterator[dict[str, Any]]:
    """The run's next `horizon` rows with the lever held, then let go. cmd: the run's own command, which returns
    when the lever is let go. Sensing (observe) changes nothing the robot does, only what the rows report."""
    command, tempo, stiffness, crouch, hold, *ease = choice
    walker, normal = run.walker, (cmd, DECIMATION, 1.0, 0.0)
    for row in range(horizon):
        on = 1 if row < hold else max(0, 1 - (row - hold + 1) / ease[0]) if ease else 0          # how much of the lever is on
        held = (command(cmd, v), tempo, stiffness, crouch) if on else normal
        if on in (0, 1):
            walker.cmd, walker.tempo, walker.stiffness, walker.crouch = held
        else:
            walker.cmd, walker.tempo, walker.stiffness, walker.crouch = [n + on * (h - n) for h, n in zip(held, normal, strict=True)]
        yield run.step(observe=observe)


class ForceEpisode(Episode):
    """A 200 ms horizontal force on the pelvis of `strength` m/s of impulse per kg of `walker.push_mass` (the unloaded robot's mass): the
    same force whatever the robot carries, so a loaded robot is pushed as hard as an unloaded one, and moved less."""

    def __init__(self, walker: Walker, seed: int, strength: float) -> None:
        super().__init__(walker, seed, "force", strength)
        self.force = walker.push_mass * strength * CTRL_HZ / FORCE_ROWS * np.array([np.cos(self.angle), np.sin(self.angle)])

    def step(self, *, observe: bool = True) -> dict[str, Any]:
        """Advance one control step while applying the 200 ms horizontal force."""
        active = 0 <= self.row - self.at < FORCE_ROWS
        force = self.walker.data.xfrc_applied[1, :2]
        force[:] = self.force if active else 0
        try:
            return super().step(observe=observe)
        finally:
            force[:] = 0


def build_episode(walker: Walker, seed: int, strength: float | None, use_force: bool, *, forward_speed: float | None = None) -> Episode:
    """A run from the seed: pushed, forced, or quiet (no strength), optionally at a set forward speed."""
    if strength is not None and use_force:
        run: Episode = ForceEpisode(walker, seed, strength)
    else:
        run = Episode(walker, seed, "push" if strength is not None else None, strength)
    if forward_speed is not None:
        walker.cmd = np.array([forward_speed, 0, 0], dtype=np.float32)
    return run


def tracking_error(walker: Walker, command: np.ndarray) -> float:
    """How far the pelvis velocity (forward, sideways, in its own frame) is from the command now, m/s."""
    base_velocity = walker.data.xmat[1].reshape(3, 3).T @ walker.data.qvel[:3]
    return float(np.linalg.norm(base_velocity[:2] - command[:2]))


def realistic_walker(robot: str, *, arms: bool = False) -> tuple[Walker, float]:
    """A walker with full training noise and estimated contact, and its calibrated gyro threshold. arms (G1 only): its arms freed."""
    spec = read_json(SENSOR_STUDY)[robot]["both"]
    walker = Walker(robot, noise=1, arms=arms)
    walker.estimate_contact(spec["contact_fit"]["indices"], spec["contact_fit"]["thresholds"])
    return walker, float(spec["calibration"]["gyro"])


@dataclass
class Alarm:
    """A run stopped at its gyro alarm: the state saved there, the velocity the legs felt, the run's own command and the alarm's row."""

    run: Episode
    state: tuple[Any, ...]
    felt: np.ndarray
    command: np.ndarray
    row: int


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


def to_alarm(run: Episode, gyro: float) -> tuple[Alarm | None, int | None]:
    """Walk the run to its gyro alarm: (the alarm, None), or (None, the row of a fall before any alarm), or (None, None)."""
    walker, command, watch = run.walker, run.walker.cmd.copy(), GyroAlarm(gyro)
    for i in range(HORIZON):
        row = run.step()
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return None, i
        if watch.fires(row):
            return Alarm(run, run.save(), row["felt_v"].copy(), command, i), None
    return None, None


def respond(alarm: Alarm, choice: tuple[Any, ...], move: Callable[[dict[str, Any], int], np.ndarray] | None = None) -> int | None:
    """The row of the fall under `choice` from the alarm, None if the run ends upright.

    move(row, k): joint-target offsets added at the k-th row after the alarm, for MOVE_ROWS rows."""
    run = alarm.run
    run.load(alarm.state)
    walker = run.walker
    for k, row in enumerate(steps(run, choice, alarm.felt, alarm.command, HORIZON - run.row, observe=move is not None)):
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return alarm.row + 1 + k
        if move is not None and k < MOVE_ROWS:
            walker.target = walker.target + move(row, k + 1).astype(np.float32)
    return None


def alarm(walker: Walker, gyro: float, seed: int, strength: float) -> Alarm | None:
    """A forced push walked to its gyro alarm. None without an alarm or after a fall."""
    return to_alarm(build_episode(walker, seed, strength, True), gyro)[0]


def offset(layers: list[np.ndarray], row: dict[str, Any], walker: Walker, since: int) -> np.ndarray:
    """The joint-target offset from what the robot senses now; zero output layer means no change."""
    t = since / CTRL_HZ
    s = np.concatenate([row["q"] - walker.default, 0.1 * row["qd"], row["gyro"], row["gravity"], row["felt_v"], [t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]])
    w1, b1, w2, b2 = layers
    return MOVE_LIMIT * np.tanh(w2 @ np.tanh(w1 @ s + b1) + b2)


def network(layers: list[np.ndarray], walker: Walker) -> Callable[[dict[str, Any], int], np.ndarray]:
    return lambda row, k: offset(layers, row, walker, k)
