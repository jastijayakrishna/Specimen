"""Physics checks: four hand-built channels with thresholds from successful runs (spec 8.2).

A strong, transparent comparison for Catch. Each channel is tied to one physical event.
"""
import numpy as np

from catch.sense.errors import FULLY_CLOSED_M, lag
from catch.world import SIM_HZ

CHANNELS = ("bump", "missed grasp", "drop", "jam")
FLOOR = np.array([0.5, 1.0, 1.0, 0.005])     # smallest scale per channel: N, flag, mm, rad


def channels(s):
    """(T, 4) raw channel values, each using past rows only."""
    T = len(s["width"])
    close, width, grasped = s["close_cmd"], s["width"], s["grasped"]
    c = np.zeros((T, 4))
    c[:, 0] = np.where(close, 0.0, np.linalg.norm(s["force"][:, :3], axis=1))    # force with an open gripper
    closed_rows, ref = 0, 0.0
    for t in range(T):
        closed_rows = closed_rows + 1 if close[t] else 0
        if not close[t]:
            ref = 0.0
        elif grasped[t]:
            ref = max(ref, width[t])                    # widest stable grasp since the gripper closed
        if closed_rows >= 0.3 * SIM_HZ and width[t] < FULLY_CLOSED_M and ref == 0.0:
            c[t, 1] = 1.0                               # closed on nothing
        if ref > 0.0:
            c[t, 2] = max(ref - width[t], 0.0) * 1000   # mm the fingers moved in after a grasp
    speed = np.linalg.norm(s["q"] - lag(s["q"], 10), axis=1) / 0.1
    c[:, 3] = np.where(speed < 0.02, np.linalg.norm(s["target"] - s["q"], axis=1), 0.0)   # pushing, not moving
    return c


class PhysicsChecks:
    def fit(self, sensed_runs):
        """Scale each channel by its 99.9th percentile over successful runs."""
        rows = np.concatenate([channels(s) for s in sensed_runs])
        self.scale = np.maximum(np.quantile(rows, 0.999, axis=0), FLOOR)
        return self

    def score(self, s):
        return (channels(s) / self.scale).max(axis=1)

    def name(self, s, row) -> str:
        return CHANNELS[int((channels(s)[row] / self.scale).argmax())]
