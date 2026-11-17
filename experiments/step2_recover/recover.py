"""A policy that acts on the alarm, with the interface of any policy in catch/policy.py.

Until the first alarm it passes the inner policy's actions through, one per control step. On the alarm it
plays one fix to its end, drops the actions the inner policy had queued, and hands back for the rest of the
run. At most one fix per run: after it the monitor is not asked again.
"""
import numpy as np

from experiments.step2_recover.fixes import FIXES


class Recover:
    def __init__(self, inner, monitor, choose, rec, model):
        """choose: (alarm row, failure name) -> name of a fix in FIXES."""
        self.inner, self.monitor, self.choose, self.rec, self.model = inner, monitor, choose, rec, model

    def reset(self, seed):
        self.inner.reset(seed)
        self.monitor.reset(seed)
        self.queue, self.fix, self.fix_steps = [], None, 0
        self.alarm, self.fix_name = (-1, ""), ""

    def __call__(self, obs):
        if self.fix is None:
            alarm = self.monitor.check(self.rec)
            if alarm:
                self.alarm, self.fix_name = alarm, self.choose(*alarm)
                self.fix, self.queue = FIXES[self.fix_name](self.rec, self.model), []
        if self.fix is not None:
            action = next(self.fix, None)
            if action is not None:
                self.fix_steps += 1
                return action[None]
        if not self.queue:
            self.queue = list(self.inner(obs))
        return self.queue.pop(0)[None]

    def log(self) -> dict:
        return {"alarm_row": np.int32(self.alarm[0]), "alarm_name": self.alarm[1], "fix": self.fix_name,
                "fix_steps": np.int32(self.fix_steps)}
