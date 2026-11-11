"""Seeded mishaps for replays on the CPU simulator (spec 5.2, laptop stage).

A mishap watches the episode, fires at most once, and reports when it started.
Its timing and strength are truth: detectors never see them.
"""
import numpy as np
import sapien

from catch.sim import rigid
from catch.world import CONTACT_N, CTRL_HZ


class Mishap:
    name = "none"

    def __init__(self, rng):
        self.rng = rng
        self.delay = int(rng.integers(0, int(0.3 * CTRL_HZ) + 1))   # fires 0.05 to 0.3 s after the trigger: a draw of 0 also waits one control step
        self.armed_at = None      # control step when the trigger condition first held
        self.row = None           # physics row when the mishap started
        self.strength = 0.0

    def before_control_step(self, rec, k):
        pass

    def before_physics_step(self, rec):
        pass

    def log(self) -> dict:
        return {"mishap": self.name, "mishap_applied": self.row is not None,
                "mishap_row": np.int32(-1 if self.row is None else self.row),
                "mishap_strength": np.float32(self.strength)}


class Bump(Mishap):
    """M1: as the hand nears the first object, before any contact, the object jumps 3-5 cm sideways."""
    name = "bump"

    def before_control_step(self, rec, k):
        if self.row is not None:
            return
        obj = rec.objects[0]
        if self.armed_at is None:
            touched = len(rec.rows["robot_contact_n"]) and max(rec.rows["robot_contact_n"]) >= CONTACT_N
            near = np.linalg.norm(rec.u.agent.tcp._objs[0].pose.p - obj._objs[0].pose.p) < 0.10
            if near and not touched:
                self.armed_at = k
            return
        if k - self.armed_at < self.delay:
            return
        if max(rec.rows["robot_contact_n"]) >= CONTACT_N:
            self.armed_at = 10 ** 9          # too late: the robot is already touching something
            return
        dist, angle = self.rng.uniform(0.03, 0.05), self.rng.uniform(0, 2 * np.pi)
        pose = obj._objs[0].pose
        obj._objs[0].set_pose(sapien.Pose(pose.p + dist * np.array([np.cos(angle), np.sin(angle), 0.0]), pose.q))
        self.row, self.strength = len(rec.rows["q"]), dist


class Drop(Mishap):
    """M2: once an object is held up, it is taken out of the fingers and falls.

    The object moves 4.5 cm straight down in one step, clear of the finger pads, and
    starts at rest. A tug strong enough to beat the grip would launch a light object at
    several m/s, because the grip holds about 50 times its weight (step 0L, amendment A8).
    """
    name = "drop"
    DOWN_M, MIN_LIFT_M = 0.045, 0.05

    def __init__(self, rng, obj_index=0):
        super().__init__(rng)
        self.obj_index = obj_index
        self.z0 = None

    def before_control_step(self, rec, k):
        obj = rec.objects[self.obj_index]
        ent = obj._objs[0]
        z = float(ent.pose.p[2])
        if self.z0 is None:
            self.z0 = z
        if self.row is not None:
            return
        held = bool(rec.u.agent.is_grasping(obj)[0])
        if self.armed_at is None:
            if held and z > self.z0 + 0.03:
                self.armed_at = k
            return
        if k - self.armed_at < self.delay or not held or z < self.z0 + self.MIN_LIFT_M:
            return
        pose = ent.pose
        ent.set_pose(sapien.Pose(pose.p - np.array([0.0, 0.0, self.DOWN_M]), pose.q))
        body = rigid(obj)
        body.set_linear_velocity(np.zeros(3, np.float32))
        body.set_angular_velocity(np.zeros(3, np.float32))
        self.row, self.strength = len(rec.rows["q"]), self.DOWN_M
