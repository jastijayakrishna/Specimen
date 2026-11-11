"""The fused detector inside the control loop: gripper-only Catch plus the physics checks, each at a 2.5% threshold.

`sense` draws its noise for a whole run at once, so the run so far is padded to a fixed length before every
call: the draws then have the same shapes each time. Sensing and both detectors are causal, so the rows up to
now are the same on every call, and the same as in an offline pass over the finished, padded run.

Sensing 1,000 rows costs 0.2 to 0.5 s on the laptop, nearly all of it in the arm model. `Stepwise` stands in
for the model there and works out only the new rows: one check then takes 0.03 to 0.09 s.
"""
from pathlib import Path

import numpy as np

from catch.detectors.catch_net import CatchDetector
from catch.detectors.physics_checks import PhysicsChecks
from catch.score import first_alarm
from catch.sense.errors import sense
from catch.sense.model import N_ARM, model_for_job
from catch.world import PRACTICE
from experiments.step1_detect import pilot_eval as pe, policy_eval

K = 1                                                             # error level
SENSED = ("q", "qd", "target", "joint_torque", "fingertip_force")    # the arrays `sense` reads


def padded(rows, n):
    """The run so far, made n rows long by repeating its last row."""
    out = {}
    for key in SENSED:
        x = np.asarray(rows[key])
        out[key] = np.concatenate([x, np.repeat(x[-1:], n - len(x), axis=0)])
    return out


class Stepwise:
    """The arm model as `sense` uses it, with the same answers, for a padded run that grows between calls.

    Every model call in `sense` works row by row, on rows that never change once recorded, and the padding
    repeats the last recorded row. So each call keeps its answer from the pass before, works out the new rows,
    and repeats the last of them over the padding.
    """

    def __init__(self, model):
        self.model = model

    def reset(self):
        self.n, self.kept = 0, []

    def begin(self, n):
        """Before each pass of `sense` over a run with n recorded rows, more than in the pass before."""
        self.done, self.n, self.call = self.n, n, 0

    def perturbed(self, rng, k):
        self.wrong = self.model.perturbed(rng, k)                 # the same draws, so the same wrong model, every pass
        return self

    def _rows(self, fn, *args):
        new = fn(*(a[self.done:self.n] for a in args))
        if self.call == len(self.kept):
            self.kept.append(np.empty((len(args[0]),) + new.shape[1:]))
        out = self.kept[self.call]
        self.call += 1
        out[self.done:self.n], out[self.n:] = new, new[-1]
        return out                                                # `sense` only reads it

    def fk(self, q):
        return {"tcp_pos": self._rows(lambda q: self.model.fk(q)["tcp_pos"], q)}

    def rnea(self, q, qd, qdd):
        return self._rows(self.wrong.rnea, q, qd, qdd)

    def mass_times(self, q, v):
        return self._rows(self.wrong.mass_times, q, v)

    def mass_matrix(self, q):
        def columns(q):                                           # ArmModel.mass_matrix in one call of rnea, not seven
            each = self.wrong.mass_times(np.repeat(q, N_ARM, axis=0), np.tile(np.eye(N_ARM), (len(q), 1)))
            return each.reshape(len(q), N_ARM, N_ARM).transpose(0, 2, 1)
        return self._rows(columns, q)

    def jacobian(self, q):
        return self._rows(self.wrong.jacobian, q)


class Monitor:
    def __init__(self, model, grip, physics, ta, tb, rows):
        self.model, self.grip, self.physics, self.ta, self.tb, self.rows = Stepwise(model), grip, physics, ta, tb, rows

    def reset(self, seed):
        self.seed = seed + 1000 * K + 7                           # of this run's sensor noise
        self.model.reset()

    def check(self, rec):
        """(row, failure name) of the first alarm in the run so far, or None."""
        n = len(rec.rows["q"])
        if n == 0:
            return None
        self.model.begin(n)
        s = self.sensed = sense(padded(rec.rows, self.rows), self.model, K, np.random.default_rng(self.seed))
        a, b = self.grip.score(s) / self.ta, self.physics.score(s) / self.tb
        row = first_alarm(np.maximum(a, b)[:n], 1.0)
        if row is None:
            return None
        return row, (self.grip if a[row] >= b[row] else self.physics).name(s, row)


class Timer:
    """No detector: "alarms" once a fixed number of control steps have passed."""

    def __init__(self, step):
        self.step = step

    def reset(self, seed):
        pass

    def check(self, rec):
        return (len(rec.rows["q"]), "timeout") if len(rec.ctrl["action"]) == self.step else None


def build(job, limit):
    """The fused monitor for runs of at most `limit` control steps, fitted as in experiments/step1_detect/policy_actionable.py."""
    policy_eval.load(job, K, Path("data/policy") / job)
    train = [(s, st) for j in PRACTICE if j != job for e, s, st in pe.episodes(j, "train", K)]
    own = [s for e, s, _ in pe.episodes(job, "train", K)[:pe.EXPECT_RUNS]]
    physics = PhysicsChecks().fit([s for s, _ in train])
    grip = CatchDetector(use_arm=False, seed=0).fit(train, expect_runs=own)
    return Monitor(model_for_job(job), grip, physics, pe.calibrated(job, K, grip.score, 0.025),
                   pe.calibrated(job, K, physics.score, 0.025), limit * 5)
