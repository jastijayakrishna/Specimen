"""Predict recovery outcomes with an ensemble of small networks."""

import numpy as np
import torch
from torch import nn

COPIES, STEPS, EDGE = 5, 300, 3.0


class Ensemble:
    """Bootstrap-resampled MLP ensemble predicting per-fix survival probabilities."""

    def __init__(self, n_fixes: int, seed: int = 0) -> None:
        self.n_fixes, self.seed = n_fixes, seed
        self.mean = np.empty(0, dtype=np.float32)
        self.scale = np.empty(0, dtype=np.float32)
        self.nets: list[nn.Module] = []

    def fit(self, x: np.ndarray, fix: np.ndarray, ok: np.ndarray) -> "Ensemble":
        """x: (decisions, inputs) what the robot felt and commanded; fix: index of the fix tried; ok: did it work."""
        torch.set_num_threads(1)                        # the same numbers on every run (amendment A22)
        x_arr = np.asarray(x, dtype=np.float32)
        fix_arr = np.asarray(fix)
        ok_arr = np.asarray(ok, dtype=np.float32)
        self.mean, self.scale = x_arr.mean(axis=0), x_arr.std(axis=0) + 1e-6
        self.nets = []
        for copy in range(COPIES):
            torch.manual_seed(self.seed + copy)
            net = nn.Sequential(nn.Linear(x_arr.shape[1], 32), nn.ReLU(), nn.Linear(32, self.n_fixes))
            rows = torch.randint(len(x_arr), (len(x_arr),))     # each copy practises on its own resample
            xs, taken, y = self._inputs(x_arr)[rows], torch.as_tensor(fix_arr)[rows, None], torch.as_tensor(ok_arr)[rows]
            opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
            for _ in range(STEPS):
                opt.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(net(xs).gather(1, taken)[:, 0], y).backward()
                opt.step()
            self.nets.append(net.eval())
        return self

    def _inputs(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.clip((np.asarray(x, dtype=np.float32) - self.mean) / self.scale, -EDGE, EDGE))

    def chances(self, x: np.ndarray) -> np.ndarray:
        """Each copy's chance that each fix works: (copies, ..., fixes)."""
        torch.set_num_threads(1)
        with torch.no_grad():
            return torch.sigmoid(torch.stack([net(self._inputs(x)) for net in self.nets])).numpy()

    def value(self, x: np.ndarray) -> np.ndarray:
        """Return the pessimistic (minimum-across-ensemble) survival probability per fix."""
        return self.chances(x).min(axis=0)
