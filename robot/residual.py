"""Contextual linear policy over the six Stage I recovery knobs and crash-safe residual replay."""

from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

from robot.checkpoint import read_csv_rows
from robot.decide import INPUTS

DIM = INPUTS


def _self_found_box() -> np.ndarray:
    from robot.self_found import BOX

    return BOX


class Residual:
    """A linear policy over the six knobs. The mean action is what a finished practice plays. See report/notes.md, Stage J."""

    def __init__(self, lr: float = 0.01, sigma: float = 0.5, dim: int = DIM) -> None:
        self.lr, self.sigma, self.baseline = lr, sigma, 0.5
        self.w, self.mean = np.zeros((6, dim)), np.zeros(6)
        self.frozen = False

    def freeze(self) -> None:
        """Confirmation and the test play this policy. Further updates would be a second policy nobody adopts."""
        if self.frozen:
            return
        self.w, self.mean = self.w.copy(), self.mean.copy()
        self.frozen = True

    def _knobs(self, unconstrained: np.ndarray) -> np.ndarray:
        box = _self_found_box()
        unit = 1 / (1 + np.exp(-np.clip(unconstrained, -20, 20)))
        return box[0] + (box[1] - box[0]) * unit

    def sample(self, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw a noisy unconstrained sample and map it to the six Stage I knob bounds."""
        z = self.mean + self.w @ np.tanh(x)
        sample = z + self.sigma * rng.normal(size=6)
        return self._knobs(sample), sample, z

    def mean_knobs(self, x: np.ndarray) -> np.ndarray:
        """Return the deterministic mean action mapped into the Stage I knob bounds."""
        return self._knobs(self.mean + self.w @ np.tanh(x))

    def update(self, x: np.ndarray, sample: np.ndarray, z: np.ndarray, reward: float) -> None:
        """Apply one REINFORCE step with clipped baseline, weights, and mean."""
        if self.frozen:
            raise RuntimeError("the search is finished; a confirmation try does not change the policy")
        advantage = reward - self.baseline
        self.baseline = float(np.clip(self.baseline + 0.05 * advantage, 0, 1))
        grad = (sample - z) / self.sigma ** 2
        self.w = np.clip(self.w + self.lr * advantage * np.outer(grad, np.tanh(x)), -2, 2)
        self.mean = np.clip(self.mean + self.lr * advantage * grad, -2, 2)


def fisher_fewer(up_new: int, tries_new: int, up_old: int, tries_old: int) -> float:
    """One-sided p that the new rule falls less often than the old, on these tries."""
    table = [[tries_new - up_new, up_new], [tries_old - up_old, up_old]]
    return float(fisher_exact(table, alternative="less").pvalue)  # type: ignore[attr-defined]


def replay(rows: np.ndarray) -> Residual:
    """The practice as the saved tries left it. Confirmation tries do not change it."""
    dim = rows.shape[1] - 18 if len(rows) else DIM
    policy = Residual(dim=dim)
    for row in rows:
        if row[2] == 0 and row[3] >= 0:          # a search try that raised the alarm
            policy.update(row[18:18 + dim], row[6:12], row[12:18], float(row[5].item()))
    return policy


def residual_rows(path: Path, *, repair: bool = False) -> np.ndarray:
    """Saved tries. The width is whatever that file used. A last line torn by a kill is dropped, so the next start repeats that try."""
    return read_csv_rows(path, default_width=18 + DIM, min_commas=17, repair=repair)


def _stayed_upright(part: np.ndarray) -> int:
    return int(np.isnan(part[:, 4]).sum()) if len(part) else 0


def adopted_mean(rows: np.ndarray) -> bool:
    """True when the confirmation tries say the mean action falls less often than doing nothing.

    Even seeds are the mean action and odd seeds are doing nothing, because the practice seed is even and confirmation starts on an even try."""
    confirm = rows[(rows[:, 2] == 1) & (rows[:, 3] >= 0)]
    mean = confirm[confirm[:, 0].astype(np.int64) % 2 == 0]
    nothing = confirm[confirm[:, 0].astype(np.int64) % 2 == 1]
    if min(len(mean), len(nothing)) == 0:
        return False
    return fisher_fewer(_stayed_upright(mean), len(mean), _stayed_upright(nothing), len(nothing)) < 0.05
