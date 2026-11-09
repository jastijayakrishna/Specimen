"""Catch: compare the contact state the robot expects with the one it feels (spec 8.1, amendment A2).

Network F reads the felt state from the sensors. Network E predicts the state from the
robot's own commands plus the state it felt 0.2 s ago. Both are trained on successful
runs only. The score is how unlikely it is that the two agree.
"""
import numpy as np
import torch
from torch import nn

from catch.detectors.features import command_features, feel_features
from catch.sense.errors import lag
from catch.truth import FREE, HOLDING, HOLDING_TOUCHING, TOUCHING

LAG_ROWS = 20           # E sees the felt state from 0.2 s ago
RECENT_CLOSE_S = 1.0    # a loss this soon after closing is a missed grasp, not a drop


def _mlp(n_in):
    return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))


def _train(net, x, y, epochs, seed):
    torch.manual_seed(seed)
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    counts = torch.bincount(y, minlength=4).float()
    weight = torch.where(counts > 0, (len(y) / (4 * counts.clamp(min=1))).clamp(max=10.0), torch.zeros(4))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    for _ in range(epochs):
        order = torch.randperm(len(x))
        for i in range(0, len(x), 256):
            idx = order[i:i + 256]
            opt.zero_grad()
            loss_fn(net(x[idx]), y[idx]).backward()
            opt.step()
    return net.eval()


def _probs(net, x):
    with torch.no_grad():
        return torch.softmax(net(torch.as_tensor(x, dtype=torch.float32)), dim=1).numpy()


class CatchDetector:
    def __init__(self, use_arm=True, use_tips=False, seed=0, epochs=12):
        self.use_arm, self.use_tips, self.seed, self.epochs = use_arm, use_tips, seed, epochs

    def _feel(self, s):
        return feel_features(s, self.use_arm, self.use_tips)

    def _expect_input(self, s, felt):
        return np.concatenate([command_features(s), lag(felt, LAG_ROWS)], axis=1)

    def fit(self, episodes):
        """episodes: list of (sensed signals, true contact state per row), successful runs only."""
        xf = np.concatenate([self._feel(s)[::2] for s, _ in episodes])
        y = np.concatenate([st[::2] for _, st in episodes])
        self.F = _train(_mlp(xf.shape[1]), xf, y, self.epochs, self.seed)
        xe = np.concatenate([self._expect_input(s, _probs(self.F, self._feel(s)))[::2] for s, _ in episodes])
        self.E = _train(_mlp(xe.shape[1]), xe, y, self.epochs, self.seed + 1)
        return self

    def probs(self, s):
        """(felt, expected): probabilities of the four contact states per row."""
        felt = _probs(self.F, self._feel(s))
        return felt, _probs(self.E, self._expect_input(s, felt))

    def score(self, s):
        felt, expected = self.probs(s)
        return -np.log(np.clip((felt * expected).sum(axis=1), 1e-6, 1.0))

    def name(self, s, row) -> str:
        """Name the mismatch at one row (spec 8.1 table)."""
        felt, expected = self.probs(s)
        e, f = int(expected[row].argmax()), int(felt[row].argmax())
        if e in (HOLDING, HOLDING_TOUCHING) and f == FREE:
            closed = s["close_cmd"]
            start = row
            while start > 0 and closed[start - 1]:
                start -= 1
            return "missed grasp" if (row - start) * 0.01 <= RECENT_CLOSE_S else "drop"
        return {(FREE, TOUCHING): "unexpected contact", (TOUCHING, FREE): "lost contact",
                (HOLDING, HOLDING_TOUCHING): "hit something while carrying",
                (HOLDING_TOUCHING, HOLDING): "lost support"}.get((e, f), "other")
