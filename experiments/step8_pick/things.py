"""New things to pick, and the dials round the unchanged picking policy. CPU simulator.

A thing is a cube that differs from the one the policy was trained on: heavier, more slippery, another size. The robot is
not told how. The dials change how the policy's own actions are carried out; the policy is never retrained:
- clamp: the fingers close as they are; once the robot feels that they hold something they stiffen by this factor, so they
         press that much harder on it (touch gently, then clamp)
- pause: control steps the arm waits after that touch before it moves on
The touch is felt, not told: the fingers stand short of where they were sent and have all but stopped.
`bank` records many tries of every dial setting on every thing once, so that learners can be compared on the same tries.
The first bank (data/pick/bank: 40 things, a squeeze that came on before the fingers closed, and a slow dial) is described in NOTES.md.

  python -m experiments.step8_pick.things 0 4        # part 0 of 4; run every part, each in its own process
  python -m experiments.step8_pick.things 0 4 back   # the same part from its last thing backwards: a second process that meets the first in the middle
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import sapien

from catch.policy import rollout
from catch.record import save_run
from catch.sim import rigid, task_objects
from catch.world import seed
from experiments.step2_recover.run import LIMIT, setup

JOB, DATA = "PickCube-v1", Path("data/pick/bank3")       # bank2 held 32 things recorded with a clamp that came on before the fingers reached the thing
THINGS, TRIES, FIRST = 300, 16, 70_000                  # things in the bank; tries of each setting on each; first seed index (unused by earlier steps)
MASS, FRICTION, HALF = (1.0, 20.0), (0.08, 1.0), (0.015, 0.03)      # ranges the things are drawn from: x mass and x friction on a log scale, half side in m
DIALS = list(itertools.product((1, 2, 3, 5, 8), (0, 10)))           # every setting of (clamp, pause); the first is the unchanged policy
BLOCKED, SLOWED = 0.004, 0.15                           # a touch: the fingers stand this far (m, both together) short of where they were sent, and covered under this share of it in a control step
KEEP = 5                                                # of the 100 rows a second that are recorded, every fifth is kept


def things() -> np.ndarray:
    """[thing, 3]: mass factor, friction factor, half side of every thing in the bank. The same every time."""
    rng = np.random.default_rng(seed("practice", JOB, FIRST))
    return np.stack([np.exp(rng.uniform(*np.log(MASS), THINGS)), np.exp(rng.uniform(*np.log(FRICTION), THINGS)), rng.uniform(*HALF, THINGS)], axis=1)


class Thing:
    """The policy with a thing under it and the dials round it."""

    def __init__(self, policy, env, thing, dials=DIALS[0]):
        self.policy, self.env, (self.mass, self.friction, self.half), (self.clamp, self.pause) = policy, env, thing, dials
        env.unwrapped.cube_half_size = float(self.half)             # read when the scene is rebuilt at the run's start

    def reset(self, s):
        robot, body = self.env.unwrapped.agent.robot._objs[0], rigid(task_objects(self.env)[0])
        body.inertia, body.mass = body.inertia * self.mass, body.mass * self.mass
        pads = [shape for link in robot.links if "finger" in link.name for shape in link.collision_shapes]
        for shape in pads + list(body.collision_shapes):
            old = shape.physical_material
            shape.physical_material = sapien.physx.PhysxMaterial(old.static_friction * self.friction, old.dynamic_friction * self.friction, old.restitution)
        self.policy.reset(s)
        self.held, self.gap, self.short = 0, 0.0, 0.0

    def touching(self, obs) -> bool:
        """Do the fingers hold something? From the robot's own readings: at this control step and the one before they stood
        short of where they were sent, and in between they covered little of what was left. Fingers that have just been sent
        shut still cover most of it; fingers that turn round are short of their target for one step only."""
        o = np.asarray(obs, dtype=np.float32).reshape(-1)           # entries 7, 8: the fingers' positions
        gap, before, was_short = float(o[7] + o[8]), self.gap, self.short
        sent = sum(max(float(finger.drive_target[0]), 0.0) for finger in self.env.unwrapped.agent.robot._objs[0].active_joints[7:])     # a finger cannot go past shut
        self.gap, self.short = gap, gap - sent
        return self.short > BLOCKED and was_short > BLOCKED and before - gap < SLOWED * was_short

    def __call__(self, obs):
        action = np.array(self.policy(obs), dtype=np.float32)
        if self.touching(obs) or self.held:
            self.held += 1
            if self.held <= self.pause:
                action[0, :7] = 0.0
            if self.held == 1:                                      # damping grows with the root of stiffness, which keeps the fingers as well damped as before
                for finger in self.env.unwrapped.agent.robot._objs[0].active_joints[7:]:
                    finger.set_drive_properties(finger.stiffness * self.clamp, finger.damping * self.clamp ** 0.5, force_limit=finger.force_limit * self.clamp, mode=finger.drive_mode)
        return action


def attempt(env, rec, policy, thing, dials, s) -> dict:
    """One try. ok: the simulator's verdict. The rest is what the robot itself reads, thinned: joint angles and torques, and its own commands."""
    e = rollout(env, rec, Thing(policy, env, thing, dials), s, LIMIT)
    return {"ok": bool(e["ok"]), "steps": int(e["steps"]), "q": e["q"][::KEEP].astype(np.float32), "torque": e["joint_torque"][::KEEP].astype(np.float32),
            "target": e["target"][::KEEP].astype(np.float32)}


def bank(part, parts, back=False):
    """Every setting on every thing, TRIES times, for the things of this part: one file per thing, written when all its tries are done."""
    env, rec, policy = setup(JOB)
    for t, thing in sorted(enumerate(things()), reverse=back):
        path = DATA / f"thing_{t}.npz"
        if t % parts != part or path.exists():
            continue
        out = {"thing": thing, "ok": np.zeros((len(DIALS), TRIES), dtype=bool), "steps": np.zeros((len(DIALS), TRIES), dtype=np.int32)}
        for d, dials in enumerate(DIALS):
            for n in range(TRIES):                                  # a try's start is the same for every setting: seed by thing and try
                a = attempt(env, rec, policy, thing, dials, seed("practice", JOB, FIRST + 1 + t * TRIES + n))
                out["ok"][d, n], out["steps"][d, n] = a["ok"], a["steps"]
                out |= {f"{k}_{d}_{n}": a[k] for k in ("q", "torque", "target")}
        save_run(path, out)
        print(f"thing {t}: {out['ok'].sum(axis=1).tolist()}", flush=True)


if __name__ == "__main__":
    bank(int(sys.argv[1]), int(sys.argv[2]), len(sys.argv) > 3)
