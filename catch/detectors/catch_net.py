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


def _train(x, y, epochs, seed):
    """A new network trained on x, y. y: class per row (ints), or a probability per class per row (soft targets).

    The seed is set before the network is made, so the seed alone fixes the starting weights and the
    order of the data, whatever ran earlier in the process."""
    torch.set_num_threads(1)        # as fast for networks this small, and the same numbers on every run
    torch.manual_seed(seed)
    net = _mlp(np.shape(x)[1])
    x = torch.as_tensor(x, dtype=torch.float32)
    soft = np.ndim(y) == 2
    y = torch.as_tensor(y, dtype=torch.float32 if soft else torch.long)
    counts = y.sum(dim=0) if soft else torch.bincount(y, minlength=4).float()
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
    torch.set_num_threads(1)
    with torch.no_grad():
        return torch.softmax(net(torch.as_tensor(x, dtype=torch.float32)), dim=1).numpy()


class CatchDetector:
    def __init__(self, use_arm=True, use_tips=False, use_torque=True, seed=0, epochs=12):
        self.use_arm, self.use_tips, self.use_torque = use_arm, use_tips, use_torque
        self.seed, self.epochs = seed, epochs

    def _feel(self, s):
        return feel_features(s, self.use_arm, self.use_tips, self.use_torque)

    def _expect_input(self, s, felt):
        return np.concatenate([command_features(s), lag(felt, LAG_ROWS)], axis=1)

    def fit(self, episodes, expect_runs=None, felt_net=None):
        """Train on successful runs only.

        episodes: list of (sensed signals, true contact state per row). F (feeling) learns
        from these; so does E (expectation) unless expect_runs is given.
        expect_runs: sensed signals of one job's successful runs, with no truth labels.
        E then learns to predict what F itself reports during that job: the robot learns
        what the job normally feels like from its own experience.
        felt_net: an already trained F to reuse (same features and training runs).
        """
        xf = np.concatenate([self._feel(s)[::2] for s, _ in episodes])
        y = np.concatenate([st[::2] for _, st in episodes])
        self.F = felt_net if felt_net is not None else _train(xf, y, self.epochs, self.seed)
        if expect_runs is None:
            xe = np.concatenate([self._expect_input(s, _probs(self.F, self._feel(s)))[::2] for s, _ in episodes])
            ye, epochs = y, self.epochs
        else:
            felt = [_probs(self.F, self._feel(s)) for s in expect_runs]
            xe = np.concatenate([self._expect_input(s, f)[::2] for s, f in zip(expect_runs, felt)])
            ye = np.concatenate([f[::2] for f in felt])
            epochs = self.epochs if len(xe) > 50_000 else self.epochs * 4      # few runs: more passes
        self.E = _train(xe, ye, epochs, self.seed + 1)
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
