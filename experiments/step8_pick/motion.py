"""A motion: one point in a box of continuous knobs round the unchanged picking policy. CPU simulator.

The policy is never retrained. A motion changes how its picking is carried out:
- close:  control steps the gripper's command takes from open to shut, so the fingers touch the thing before they press.
          The arm waits while the command is on its way.
- square: the most the fingers' line may be off square to the thing's faces before the touch (degrees). The wrist turns the hand
          until it is within that, and while it is more than NEAR beyond it the arm waits. 45 allows everything.
- height: the policy is shown the thing and its goal this much higher than they are (m), so the fingers close that much higher on the thing
- clamp, delay: `delay` control steps after the touch the fingers stiffen by `clamp`, so they press that much harder
Two more knobs were built and tested and then left out, because in the pilot (NOTES.md) neither changed any thing's
successes by 3 of 6: a pause after the touch, and a slower lift.
The touch is felt, not told, from the fingers' positions alone: at two control steps running they were sent further shut than
they are, and over the last step they covered little of what remained. (Their speed readings do not say it: in the simulator
they stay well above zero while a thing is held. And fingers that were only just told to close have not moved either.)
The unchanged way is `things.Thing` with its first setting and is not searched. The point NEUTRAL of the box moves the robot
exactly as it does (a test holds it).
"""
import numpy as np

from catch.policy import rollout
from catch.record import Recorder
from experiments.step2_recover.run import LIMIT
from experiments.step8_pick.learn import signature
from experiments.step8_pick.things import KEEP, Thing

# Each knob's value at 0 and at 1 of its range. A motion is a share of every range; the clamp's are powers of ten.
BOX = {"clamp": (0.0, 1.0), "delay": (0, 12), "height": (-0.015, 0.015), "square": (45.0, 0.0), "close": (1, 10)}
NEUTRAL = np.array([0, 0, 0.5, 0, 0.0])
NEAR = 5.0
BLOCKED, SLOWED = 0.004, 0.15   # a touch: the fingers are this far (m, both together) from where they were sent, and in a control step covered less than this share of the way
                                # (free fingers cover a quarter to a half)
WRIST_STEP = 0.1                # radians the wrist's target moves for an action of 1 (the simulator clips actions at 1)


def knobs(point) -> dict:
    """The knobs' values at a point of the box."""
    low, high = np.array(list(BOX.values())).T
    k = dict(zip(BOX, (low + np.asarray(point) * (high - low)).tolist()))
    return k | {"clamp": 10 ** k["clamp"]} | {name: round(k[name]) for name in ("delay", "close")}


def off_square(hand, thing) -> float:
    """Degrees, -45 to 45, between the line the fingers close along (the hand's y axis) and the thing's nearest face, seen from above.
    Both are quaternions (w, x, y, z), as the simulator gives them."""
    (w, x, y, z), (a, b, c, d) = hand, thing
    fingers, face = np.arctan2(1 - 2 * (x * x + z * z), 2 * (x * y - w * z)), np.arctan2(2 * (b * c + a * d), 1 - 2 * (c * c + d * d))
    return float((np.degrees(fingers - face) + 45) % 90 - 45)


class Motion(Thing):
    """The policy with a thing under it and a motion round it."""

    def __init__(self, policy, env, thing, point):
        super().__init__(policy, env, thing)
        self.k = knobs(point)

    def reset(self, s):
        super().reset(s)
        self.sent, self.gap, self.short, self.since = 1.0, 0.0, False, 0        # a control step ago: the gripper's command, the fingers' gap, were they short of where they were sent; steps since the touch

    def __call__(self, obs):
        k, shown = self.k, np.asarray(obs, dtype=np.float32).reshape(1, -1).copy()
        off = off_square(shown[0, 22:26], shown[0, 32:36])
        shown[0, [28, 31, 38]] += k["height"]               # the goal's height, the thing's, and the thing's above the hand
        action = np.array(self.policy(shown), dtype=np.float32)
        wish = np.clip(action[0, 7], -1, 1)
        action[0, 7] = self.sent = max(wish, self.sent - 2 / k["close"])
        fingers, gap = self.env.unwrapped.agent.robot._objs[0].active_joints[7:], float(shown[0, 7] + shown[0, 8])
        to = sum(max(float(f.drive_target[0]), 0.0) for f in fingers)          # where the last step sent the fingers; they cannot pass shut
        touch = self.short and gap - to > BLOCKED and self.gap - gap < SLOWED * (self.gap - to)
        self.gap, self.short = gap, gap - to > BLOCKED
        if self.since or touch:
            self.since += 1
            if self.since == 1 + k["delay"]:                # as things.Thing clamps, at a time of the motion's choosing
                for finger in fingers:
                    finger.set_drive_properties(finger.stiffness * k["clamp"], finger.damping * k["clamp"] ** 0.5, force_limit=finger.force_limit * k["clamp"], mode=finger.drive_mode)
        elif self.sent > wish:
            action[0, :7] = 0.0
        elif abs(off) > k["square"]:
            turn = off - np.clip(off, -k["square"], k["square"])
            action[0, 6] = np.radians(turn) / WRIST_STEP    # the wrist is the last joint; as its angle grows the fingers' line turns the other way
            if abs(turn) > NEAR:
                action[0, :6] = 0.0
        return action


class Light(Recorder):
    """The recorder with only what a try's feel is read from, every KEEP-th physics step. A try then takes under half the time
    and the robot moves exactly as under the full recorder (a test holds it)."""

    def start(self):
        super().start()
        self.steps = 0

    def _on_physics_step(self):
        if self.steps % KEEP == 0:
            self.rows["q"].append(np.array(self.art.qpos, dtype=np.float32))
            self.rows["target"].append(np.array([float(j.drive_target[0]) for j in self.art.active_joints], dtype=np.float32))
            self.rows["joint_torque"].append(np.asarray(self.art.get_link_incoming_joint_forces(), dtype=np.float32)[1:8, 3])
        self.steps += 1

    def on_control_step(self, action, info):
        pass

    def episode(self) -> dict:
        return {k: np.stack(self.rows[k]) for k in ("q", "target", "joint_torque")}


def tried(env, rec, way, s) -> tuple:
    """One live try of a way of picking (a Thing or a Motion) from the start with seed s: did it work, by the simulator's check,
    and what the robot felt (learn.signature)."""
    e = rollout(env, rec, way, s, LIMIT)
    return bool(e["ok"]), signature(e["q"], e["joint_torque"], e["target"])
