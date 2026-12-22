"""What the stages share: a response held from an alarm, pushes and forces, and the realistic stages' gyro alarm.

A response is a command function, a gait-clock pace, a torque factor, a crouch, a hold and an optional ease back. From Stage K on,
the walker senses as a real robot would (full training noise, foot contact estimated from joint torque), a push is a 200 ms force,
and the alarm is the gyro alarm the sensor study calibrated. to_alarm walks a run to that alarm; respond tries a response from there.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from robot.checkpoint import read_json
from robot.paths import RESULTS
from robot.recovery.alarm import held_score, threshold_matching
from robot.recovery.sensors import TriggerWatch
from robot.walker import CTRL_HZ, DECIMATION, SECONDS, Episode, Walker, fallen

HORIZON = SECONDS * CTRL_HZ         # rows of a run
TEST_STRENGTH = {"g1": 1.25, "h1": 1.5}   # m/s: the sensor study's frozen push strengths
MOVE_LIMIT = 0.25                   # rad: the most a learned move offsets a joint target
SHORT_WATCH = 5 * CTRL_HZ           # rows after the alarm the outcome was watched until Stage I
FORCE_ROWS = CTRL_HZ // 5           # a force acts for 0.2 s
MOVE_ROWS = int(1.5 * CTRL_HZ)      # learned joint moves act for 1.5 s after the alarm
KNOBS = ("forward", "sideways", "clock", "torques", "hold_s", "ease_s")
SENSOR_STUDY = RESULTS / "validation-fresh.json"        # per robot: the contact fit and the gyro threshold the sensor study froze
EFFORT = np.array([200, 200, 200, 300, 40] * 2, float)  # the H1's leg torque limits in unitree_rl_gym's h1.urdf, N·m
SPEED = np.array([23, 23, 23, 14, 9] * 2, float)         # and its joint speed limits, rad/s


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


def response(knobs: np.ndarray | list[float]) -> tuple[Any, ...]:
    """The lever of a point in the six-knob box. Do nothing has no knobs (nan): the lever that changes nothing."""
    if np.isnan(knobs[0]):
        return lever()
    forward, side, clock, torques, hold_s, ease_s = map(float, knobs)
    return lever(with_it(np.array([forward, side])), clock, torques, hold_s=hold_s, ease_s=round(ease_s * CTRL_HZ) / CTRL_HZ)


def steps(
    run: Any,
    choice: tuple[Any, ...],
    v: np.ndarray,
    cmd: np.ndarray,
    horizon: int | None = None,
    *,
    observe: bool = True,
) -> Iterator[dict[str, Any]]:
    """The run's next `horizon` rows (None: SHORT_WATCH) with the lever held, then let go. cmd: the run's own command, which returns
    when the lever is let go. Sensing (observe) changes nothing the robot does, only what the rows report."""
    command, tempo, stiffness, crouch, hold, *ease = choice
    walker, normal = run.walker, (cmd, DECIMATION, 1.0, 0.0)
    for row in range(SHORT_WATCH if horizon is None else horizon):
        on = 1 if row < hold else max(0, 1 - (row - hold + 1) / ease[0]) if ease else 0          # how much of the lever is on
        held = (command(cmd, v), tempo, stiffness, crouch) if on else normal
        if on in (0, 1):
            walker.cmd, walker.tempo, walker.stiffness, walker.crouch = held
        else:
            walker.cmd, walker.tempo, walker.stiffness, walker.crouch = [n + on * (h - n) for h, n in zip(held, normal, strict=True)]
        yield run.step(observe=observe)


def branch(
    run: Any,
    levers: Iterable[tuple[Any, ...]],
    v: np.ndarray,
    horizon: int | None = None,
) -> np.ndarray:
    """Seconds to the fall under each of the levers from where the run stands, nan without one inside the watch. The run is left where it was.

    v: the pelvis velocity in its own frame that the levers read. horizon: rows watched, None for SHORT_WATCH."""
    walker = run.walker
    saved, cmd = run.save(), walker.cmd
    lever_list = list(levers)
    fall_s = np.full(len(lever_list), np.nan)
    try:
        for i, choice in enumerate(lever_list):
            run.load(saved)
            for row, now in enumerate(steps(run, choice, v, cmd, horizon, observe=False)):
                if fallen(now["height"], now["tilt"], walker.fall_height):
                    fall_s[i] = (row + 1) / CTRL_HZ
                    break
    finally:
        run.load(saved)
    return fall_s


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


def realistic_walker(robot: str) -> tuple[Walker, float]:
    """A walker with full training noise and estimated contact, and its calibrated gyro threshold."""
    spec = read_json(SENSOR_STUDY)[robot]["both"]
    walker = Walker(robot, noise=1)
    walker.estimate_contact(spec["contact_fit"]["indices"], spec["contact_fit"]["thresholds"])
    return walker, float(spec["calibration"]["gyro"])


def limited(lag: int = 0, speed: bool = False) -> Walker:
    """The realistic H1 with every leg actuator clamped to its URDF torque limit and joint targets `lag` physics steps late; with
    speed, each motor also follows its torque-speed line up to the URDF speed limit."""
    walker, _ = realistic_walker("h1")
    walker.model.actuator_forcelimited[:] = 1
    walker.model.actuator_forcerange[:] = np.stack([-EFFORT, EFFORT], 1)
    walker.lag = lag
    if speed:
        walker.motor = (EFFORT, SPEED)
    return walker


@dataclass
class Alarm:
    """A run stopped at its gyro alarm: the state saved there, the velocity the legs felt, the run's own command and the alarm's row."""

    run: Episode
    state: tuple[Any, ...]
    felt: np.ndarray
    command: np.ndarray
    row: int


def to_alarm(run: Episode, gyro: float, start: int = 0, see: Callable[[dict[str, Any]], Any] | None = None) -> tuple[Alarm | None, int | None]:
    """Walk the run from row `start` to its gyro alarm: (the alarm, None), or (None, the row of a fall before any alarm), or (None, None).

    see: called with every row, before the fall rule reads it."""
    walker, command, watch = run.walker, run.walker.cmd.copy(), TriggerWatch(np.inf, gyro, None)
    for i in range(start, HORIZON):
        row = run.step()
        if see is not None:
            see(row)
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return None, i
        if "gyro" in watch.see(row):
            return Alarm(run, run.save(), row["felt_v"].copy(), command, i), None
    return None, None


def respond(alarm: Alarm, choice: tuple[Any, ...], move: Callable[[dict[str, Any], int], np.ndarray] | None = None, moved: list | None = None) -> int | None:
    """The row of the fall under `choice` from the alarm, None if the run ends upright.

    move(row, k): joint-target offsets added at the k-th row after the alarm, for MOVE_ROWS rows; each is appended to `moved`."""
    run = alarm.run
    run.load(alarm.state)
    walker = run.walker
    for k, row in enumerate(steps(run, choice, alarm.felt, alarm.command, HORIZON - run.row, observe=move is not None)):
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return alarm.row + 1 + k
        if move is not None and k < MOVE_ROWS:
            delta = move(row, k + 1).astype(np.float32)
            walker.target = walker.target + delta
            if moved is not None:
                moved.append(delta)
    return None


def quiet_walk(walker: Walker, seed: int, *, track: bool = False) -> tuple[float, float, bool, float | None]:
    """One quiet walk: its highest held velocity and gyro scores, whether it fell, and its mean tracking error (None untracked)."""
    run = build_episode(walker, seed, None, True)
    command, watch, errors, fell = walker.cmd.copy(), TriggerWatch(np.inf, np.inf, None), [], False
    for _ in range(HORIZON):
        row = run.step()
        if track:
            errors.append(tracking_error(walker, command))
        if fallen(row["height"], row["tilt"], walker.fall_height):
            fell = True
            break
        watch.see(row)
    peaks = [float(held_score(scores).max(initial=-np.inf)) for scores in (watch.velocity, watch.tilt)]
    return peaks[0], peaks[1], fell, float(np.mean(errors)) if track else None


def gyro_rule(walker: Walker, seeds: Iterable[int]) -> dict[str, Any]:
    """The sensor study's gyro rule on quiet walks: the threshold 1 in 20 of them cross."""
    _, peaks, fell, _ = zip(*(quiet_walk(walker, seed) for seed in seeds), strict=True)
    threshold, hits = threshold_matching(peaks, len(peaks) // 20)
    return {"gyro": threshold, "hits": hits, "quiet_falls": sum(fell)}


def alarm(walker: Walker, gyro: float, seed: int, strength: float) -> Alarm | None:
    """A forced push walked to its gyro alarm. None without an alarm or after a fall."""
    return to_alarm(build_episode(walker, seed, strength, True), gyro)[0]


def recover(case: Alarm, base: tuple[Any, ...], move: Callable[[dict[str, Any], int], np.ndarray] | None, moved: list | None = None) -> tuple[bool, float]:
    """The knob response from the alarm, with the move's joint offsets: (fell, share of the rest of the run survived)."""
    fall = respond(case, base, move, moved)
    return fall is not None, 1.0 if fall is None else (fall - case.row) / (HORIZON - case.row - 1)


def arms(walker: Walker, gyro: float, seed: int, strength: float, base: tuple[Any, ...], moves: dict[str, Any]) -> dict[str, Any]:
    """A push walked to its gyro alarm, then whether each move (None: the knob response alone) fell from the state saved there."""
    at = alarm(walker, gyro, seed, strength)
    return {"seed": seed, "alarm": None} if at is None else {"seed": seed, "alarm": at.row} | {k: recover(at, base, m)[0] for k, m in moves.items()}


def offset(layers: list[np.ndarray], row: dict[str, Any], walker: Walker, since: int) -> np.ndarray:
    """The joint-target offset from what the robot senses now; zero output layer means no change."""
    t = since / CTRL_HZ
    s = np.concatenate([row["q"] - walker.default, 0.1 * row["qd"], row["gyro"], row["gravity"], row["felt_v"], [t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]])
    w1, b1, w2, b2 = layers
    return MOVE_LIMIT * np.tanh(w2 @ np.tanh(w1 @ s + b1) + b2)


def network(layers: list[np.ndarray], walker: Walker) -> Callable[[dict[str, Any], int], np.ndarray]:
    return lambda row, k: offset(layers, row, walker, k)


def score(fell: bool, survived: float) -> float:
    return (0.0 if fell else 1.0) + 0.5 * survived
