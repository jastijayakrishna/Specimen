"""Self-made mishaps for practice: at a random moment the robot spoils its own run for up to a second.

It opens its gripper, closes it, or jerks its arm; "none" leaves the run alone, so that practice also shows
what a false alarm looks like. It needs nothing but its own actions, so a real robot could practise the same
way. The simulator's mishaps (catch/stress/mishaps.py) are kept for the test.
"""
import numpy as np

KINDS = ("none", "open", "close", "jerk")
START_STEPS, LAST_STEPS, JERK = (0, 40), (2, 21), 0.5     # starts in the first 2 s, lasts 0.1 to 1 s; jerk in action units


class Sabotage:
    """A policy that passes the inner policy's actions through, except during one spoiled stretch."""

    def __init__(self, policy, kind, rng):
        self.policy, self.kind = policy, kind
        self.start = int(rng.integers(*START_STEPS))
        self.end = self.start + int(rng.integers(*LAST_STEPS))
        self.jerk = JERK * rng.choice([-1.0, 1.0], 7)

    def reset(self, seed):
        self.policy.reset(seed)
        self.step = 0

    def __call__(self, obs):
        actions = np.array(self.policy(obs), dtype=np.float32)
        for action in actions:
            if self.start <= self.step < self.end:
                if self.kind == "jerk":
                    action[:7] = self.jerk
                elif self.kind != "none":
                    action[7] = 1.0 if self.kind == "open" else -1.0
            self.step += 1
        return actions

    def log(self) -> dict:
        return {"sabotage": self.kind, "sabotage_start": np.int32(self.start), "sabotage_end": np.int32(self.end)}
