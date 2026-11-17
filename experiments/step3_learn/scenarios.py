"""Changed worlds for practice and test: one seeded change per run, of a random size.

- slippery: friction of the object and the finger pads x factor
- heavy: the object's mass / factor
- weak joint: one arm joint's largest motor torque x factor (a damaged motor)
The factor is drawn between 0.02 and 1 on a log scale, so half the worlds are within 7x of normal; "none"
changes nothing. Every seed is a different world, so there are as many scenarios as seeds.
"""
import numpy as np
import sapien

from catch.sim import rigid, task_objects

KINDS = ("none", "slippery", "heavy", "weak joint")
LEAST = 0.02


class World:
    """A policy wrapper that changes nothing about the actions: `rollout` resets the policy right after the
    simulator, which is the one moment the world can be changed before the run starts."""

    def __init__(self, policy, env, kind, rng):
        self.policy, self.env, self.kind = policy, env, kind
        self.factor, self.joint = float(np.exp(rng.uniform(np.log(LEAST), 0.0))), int(rng.integers(7))

    def reset(self, seed):
        robot, body = self.env.unwrapped.agent.robot._objs[0], rigid(task_objects(self.env)[0])
        if self.kind == "slippery":
            pads = [shape for link in robot.links if "finger" in link.name for shape in link.collision_shapes]
            for shape in pads + list(body.collision_shapes):
                old = shape.physical_material
                shape.physical_material = sapien.physx.PhysxMaterial(old.static_friction * self.factor, old.dynamic_friction * self.factor, old.restitution)
        elif self.kind == "heavy":
            body.inertia, body.mass = body.inertia / self.factor, body.mass / self.factor
        elif self.kind == "weak joint":
            joint = robot.active_joints[self.joint]
            joint.set_drive_properties(joint.stiffness, joint.damping, force_limit=joint.force_limit * self.factor, mode=joint.drive_mode)
        self.policy.reset(seed)

    def __call__(self, obs):
        return self.policy(obs)

    def log(self) -> dict:
        return {"world": self.kind, "world_factor": np.float32(self.factor), "world_joint": np.int32(self.joint)}
