"""Streaming disturbance triggers, threshold matching, and torque-based foot contact estimation."""

from collections.abc import Callable
from math import isnan
from typing import Any

import numpy as np

from robot.recovery.alarm import PERSIST_ROWS, first_alarm, held_maxima, threshold_matching
from robot.recovery.run import BINS, START, WINDOW
from robot.walker import CONTACT_N, CTRL_HZ, SECONDS, Episode, Walker, fallen

JOINT_KINDS = ("knee", "ankle_pitch", "ankle_roll")
# The H1 names its one ankle joint `ankle_joint` and has no ankle roll. The G1 uses the longer names.
JOINT_NAMES = {
    "knee": ("{side}_knee_joint",),
    "ankle_pitch": ("{side}_ankle_pitch_joint", "{side}_ankle_joint"),
    "ankle_roll": ("{side}_ankle_roll_joint",),
}


def matched(score: dict[str, np.ndarray], velocity_threshold: float, fit: int = 50, calibrate: int = 150) -> dict[str, Any]:
    """Fit gyro threshold and blind-alarm schedule on quiet runs held out from velocity threshold calibration."""
    fresh = slice(fit + calibrate, None)
    velocity, gyro = held_maxima(score["velocity"][fresh]), held_maxima(score["tilt_rate"][fresh])
    target = int(np.sum(velocity > velocity_threshold))
    gyro_threshold, gyro_hits = threshold_matching(gyro, target)
    rows = [first_alarm(run, velocity_threshold) for run in score["velocity"][fresh]]
    rows = [row for row in rows if row is not None]
    return {
        "gyro_threshold": gyro_threshold,
        "velocity_false_alarms": target,
        "of": len(velocity),
        "gyro_false_alarms": gyro_hits,
        "blind_rate": target / len(velocity) if len(velocity) else 0.0,
        "blind_rows": rows,
    }


def blind_row(seed: int, rate: float, when: list[int], stream: int = 11) -> int:
    """Return the seeded row on which a blind alarm fires, or -1 if it does not fire."""
    rng = np.random.default_rng([int(seed), stream])
    if not len(when) or rng.random() >= rate:
        return -1
    return int(when[rng.integers(len(when))])


def _past(values: list[float], index: int, width: int) -> float:
    """Mean of the last `width` values, or -inf before START (matching `robot.recovery.run.windowed`)."""
    if index < START:
        return -np.inf
    return float(np.mean(values[index - width + 1:index + 1]))


class TriggerWatch:
    """Incremental velocity, gyro, and blind alarm monitor matching `robot.recovery.run.scores` + `first_alarm`."""

    def __init__(self, velocity_threshold: float, gyro_threshold: float, blind: int | None) -> None:
        self.velocity_threshold = velocity_threshold
        self.gyro_threshold = gyro_threshold
        self.blind = blind
        self.felt: list[np.ndarray] = []
        self.gyro: list[float] = []
        self.gap: list[float] = []
        self.velocity: list[float] = []
        self.tilt: list[float] = []
        self.rows: dict[str, int] = {}

    def _held(self, scores: list[float], index: int) -> float:
        if index < PERSIST_ROWS - 1:
            return -np.inf
        return min(np.inf if isnan(value) else value for value in scores[index - PERSIST_ROWS + 1:index + 1])

    def see(self, row: dict[str, Any]) -> dict[str, int]:
        """Ingest one step row and return any newly fired triggers mapped to the current step index."""
        index = len(self.felt)
        felt = np.asarray(row["felt_v"][:2], float)
        self.felt.append(felt.copy())
        self.gyro.append(float(np.linalg.norm(np.asarray(row["gyro"][:2], float))))
        self.gap.append(0.0 if index < BINS else float(np.linalg.norm(felt - self.felt[index - BINS])))
        self.velocity.append(_past(self.gap, index, PERSIST_ROWS))
        self.tilt.append(_past(self.gyro, index, WINDOW))
        fired: dict[str, int] = {}
        if "velocity" not in self.rows and self._held(self.velocity, index) > self.velocity_threshold:
            self.rows["velocity"] = index
            fired["velocity"] = index
        if "gyro" not in self.rows and self._held(self.tilt, index) > self.gyro_threshold:
            self.rows["gyro"] = index
            fired["gyro"] = index
        if self.blind is not None and self.blind >= 0 and index == self.blind and "blind" not in self.rows:
            self.rows["blind"] = index
            fired["blind"] = index
        return fired


def rollout_baseline(
    run: Any,
    watch: TriggerWatch,
    horizon: int,
    *,
    watch_before_fall: bool = False,
    track_fn: Callable[[], float] | None = None,
    observe_until: int | None = None,
) -> tuple[dict[str, tuple[tuple[Any, ...], np.ndarray, int]], int | None, list[float]]:
    """Run an unintervened episode while collecting first-firing trigger snapshots: (caught, the fall's row or None, tracked errors).

    watch_before_fall: the falling row is watched too. observe_until: sensing stops once this many triggers are caught."""
    caught: dict[str, tuple[tuple[Any, ...], np.ndarray, int]] = {}
    errors: list[float] = []
    for index in range(horizon):
        sensing = observe_until is None or len(caught) < observe_until
        row = run.step(observe=sensing)
        if track_fn is not None:
            errors.append(track_fn())
        fell = fallen(row["height"], row["tilt"], run.walker.fall_height)
        if sensing and (watch_before_fall or not fell):
            for name, alarm in watch.see(row).items():
                caught[name] = (run.save(), row["felt_v"].copy(), alarm)
        if fell:
            return caught, index, errors
    return caught, None, errors


def forward(
    walker: Walker,
    seed: int,
    strength: float | None,
    velocity_threshold: float,
    gyro_threshold: float,
    blind: int | None,
) -> tuple[Episode, dict[str, tuple[tuple[Any, ...], np.ndarray, int]], bool]:
    """Run one unintervened episode, snapshotting simulator state at each trigger's first firing."""
    run = Episode(walker, seed, "push" if strength is not None else None, strength)
    watch = TriggerWatch(velocity_threshold, gyro_threshold, blind)
    caught, fall_index, _ = rollout_baseline(run, watch, SECONDS * CTRL_HZ, watch_before_fall=True)
    return run, caught, fall_index is not None


def actuated_index(model: Any, side: str, kind: str) -> int | None:
    """Return the actuated-DoF column index for `(side, kind)`, or None if the robot lacks that joint."""
    for pattern in JOINT_NAMES[kind]:
        try:
            joint = model.joint(pattern.format(side=side))
        except KeyError:
            continue
        return int(model.jnt_dofadr[joint.id]) - 6
    return None


def balanced(predicted: np.ndarray, down: np.ndarray) -> float:
    """Compute balanced accuracy for binary contact predictions."""
    down = np.asarray(down, bool)
    true_positive = predicted[down].mean() if down.any() else 0.0
    true_negative = (~predicted[~down]).mean() if (~down).any() else 0.0
    return float(0.5 * (true_positive + true_negative))


def fit_threshold(torque: np.ndarray, down: np.ndarray) -> tuple[float, float]:
    """Pick the |torque| threshold on a quantile grid maximizing balanced contact accuracy."""
    magnitude = np.abs(np.asarray(torque, float)).ravel()
    down = np.asarray(down, bool).ravel()
    grid = np.quantile(magnitude, np.linspace(0.02, 0.98, 49))
    best = max(grid, key=lambda threshold: balanced(magnitude >= threshold, down))
    return float(best), balanced(magnitude >= best, down)


def fit_contact(model: Any, log: dict[str, np.ndarray], fit: int = 50) -> dict[str, Any]:
    """Select the joint kind and per-foot torque thresholds best matching quiet foot contact."""
    force, torque = log["foot_force"][:fit], log["torque"][:fit]
    best: dict[str, Any] | None = None
    for kind in JOINT_KINDS:
        indices = [actuated_index(model, side, kind) for side in ("left", "right")]
        if None in indices:
            continue
        picked = [(index, *fit_threshold(torque[:, :, index], force[:, :, foot] >= CONTACT_N)) for foot, index in enumerate(indices)]
        score = [accuracy for _, _, accuracy in picked]
        if best is None or float(np.mean(score)) > best["balanced_accuracy"]:
            best = {
                "joint": kind,
                "indices": [index for index, _, _ in picked],
                "thresholds": [threshold for _, threshold, _ in picked],
                "balanced_accuracy": float(np.mean(score)),
                "per_foot_balanced_accuracy": [float(s) for s in score],
            }
    if best is None:
        raise RuntimeError("none of knee, ankle pitch, or ankle roll is on this robot")
    return best
