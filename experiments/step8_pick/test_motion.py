import numpy as np
import pytest

from catch.policy import rollout
from catch.world import seed
from experiments.step2_recover.run import LIMIT, setup
from experiments.step8_pick.learn import signature
from experiments.step8_pick.motion import BOX, NEUTRAL, Light, Motion, knobs, off_square, tried
from experiments.step8_pick.things import JOB, KEEP, Thing

CUBE = (1.0, 1.0, 0.02)                                     # the cube the policy was trained on


def about_vertical(degrees) -> np.ndarray:
    """A thing turned about the vertical, as a quaternion (w, x, y, z)."""
    return np.array([np.cos(np.radians(degrees) / 2), 0, 0, np.sin(np.radians(degrees) / 2)])


def turned_hand(degrees) -> np.ndarray:
    """A hand that points straight down, turned about the vertical: the turn times half a turn about x."""
    return np.array([0, np.cos(np.radians(degrees) / 2), np.sin(np.radians(degrees) / 2), 0])


def point(**asked) -> np.ndarray:
    """The neutral motion with the named knobs moved to these shares of their ranges."""
    out = NEUTRAL.copy()
    for name, share in asked.items():
        out[list(BOX).index(name)] = share
    return out


class Scripted:
    """A made-up policy and what it sees. The arm always moves the same way. The gripper is told to shut at the policy's `close`-th
    step; at the next step the fingers are on their way, and from the one after they rest on a thing `width` wide."""

    def __init__(self, close=4, width=0.04, hand=turned_hand(0), thing=about_vertical(0)):
        self.close, self.width, self.hand, self.thing = close, width, hand, thing

    def reset(self, s):
        self.n, self.shown = 0, []

    def obs(self):
        """What the robot reads before the policy's next step."""
        obs = np.zeros(42, dtype=np.float32)
        obs[22:26], obs[32:36] = self.hand, self.thing
        obs[7:9] = 0.04 if self.n < self.close else 0.03 if self.n == self.close else self.width / 2            # the fingers' positions
        return obs

    def __call__(self, obs):
        self.n += 1
        self.shown.append(np.array(obs).reshape(-1))
        return np.array([[0.5] * 7 + [1.0 if self.n < self.close else -1.0]])


def made_up(policy, **asked):
    """A motion round a made-up policy, with no simulator under it. The fingers only note how they were stiffened."""
    fingers = [type("Finger", (), {"stiffness": 1000.0, "damping": 100.0, "force_limit": 100.0, "drive_mode": "force", "drive_target": property(lambda self: [0.04 if policy.n <= policy.close else -0.01]),     # where the step before sent them
                                   "set_drive_properties": lambda self, stiffness, damping, force_limit, mode: vars(self).update(stiffness=stiffness, damping=damping, force_limit=force_limit)})()
               for _ in range(2)]
    robot = type("Robot", (), {"active_joints": [None] * 7 + fingers})()
    env = type("Env", (), {"unwrapped": type("U", (), {"agent": type("A", (), {"robot": type("R", (), {"_objs": [robot]})()})()})()})()
    motion = Motion(policy, env, CUBE, point(**asked))
    policy.reset(0)
    motion.sent, motion.gap, motion.short, motion.since = 1.0, 0.0, False, 0        # as reset leaves them, without a simulator
    return motion, fingers


def run(motion, steps) -> np.ndarray:
    return np.concatenate([motion(motion.policy.obs()) for _ in range(steps)])


def test_a_motion_is_a_point_of_the_box_and_the_neutral_motion_changes_nothing():
    assert knobs(NEUTRAL) == {"clamp": 1.0, "delay": 0, "height": 0.0, "square": 45.0, "close": 1}
    most = knobs(np.ones(len(BOX)))
    assert most == {"clamp": pytest.approx(10.0), "delay": 12, "height": pytest.approx(0.015), "square": 0.0, "close": 10}
    assert knobs(np.zeros(len(BOX)))["height"] == pytest.approx(-0.015) and knobs(point(clamp=0.5))["clamp"] == pytest.approx(10 ** 0.5)      # the clamp is on a log scale
    assert all(isinstance(most[name], int) for name in ("delay", "close"))             # control steps are whole
    motion, fingers = made_up(Scripted())
    assert np.array_equal(run(motion, 30), np.array([[0.5] * 7 + [1.0]] * 3 + [[0.5] * 7 + [-1.0]] * 27)) and fingers[0].stiffness == 1000.0


def test_off_square_is_the_angle_between_the_fingers_line_and_the_things_nearest_face():
    assert off_square(turned_hand(0), about_vertical(0)) == pytest.approx(0, abs=1e-6)
    assert off_square(turned_hand(30), about_vertical(0)) == pytest.approx(30) and off_square(turned_hand(0), about_vertical(30)) == pytest.approx(-30)
    assert off_square(turned_hand(100), about_vertical(0)) == pytest.approx(10)                 # a cube looks the same after a quarter turn
    assert off_square(turned_hand(50), about_vertical(0)) == pytest.approx(-40) and off_square(turned_hand(20), about_vertical(200)) == pytest.approx(0, abs=1e-5)


def test_the_touch_is_felt_when_the_fingers_were_sent_further_shut_than_they_are_and_hardly_moved():
    motion, _ = made_up(Scripted(close=4))
    felt = []
    for _ in range(10):
        run(motion, 1)
        felt.append(motion.since)
    assert felt == [0] * 6 + [1, 2, 3, 4]                   # told to shut at step 4, on their way at 5, on the thing at 6 but having come a third of the way, at rest on it at 7
    motion, _ = made_up(Scripted(close=4, width=0.0))
    run(motion, 40)
    assert motion.since == 0                                # fingers that shut on nothing have touched nothing


def test_the_fingers_stiffen_by_the_clamp_only_once_the_delay_after_the_touch_has_passed():
    motion, fingers = made_up(Scripted(close=4), clamp=0.5, delay=0.5)                           # the touch is felt at step 7; clamp x 3.16, 6 steps later
    run(motion, 7 + 5)
    assert motion.since == 6 and [f.stiffness for f in fingers] == [1000.0] * 2
    run(motion, 1)
    assert [f.stiffness for f in fingers] == pytest.approx([3162.28] * 2, rel=1e-4) and fingers[0].force_limit == pytest.approx(316.228, rel=1e-4)
    assert fingers[0].damping == pytest.approx(100 * 10 ** 0.25)                                 # damping grows with the root, as in things.Thing
    run(motion, 20)
    assert fingers[0].stiffness == pytest.approx(3162.28, rel=1e-4)                              # once
    motion, fingers = made_up(Scripted(close=4), clamp=1.0)
    run(motion, 6)
    assert fingers[0].stiffness == 1000.0
    run(motion, 1)
    assert fingers[0].stiffness == pytest.approx(10_000.0)                                       # with no delay, at the touch


def test_the_grippers_command_falls_from_open_to_shut_over_the_closing_steps_and_the_arm_waits_meanwhile():
    motion, _ = made_up(Scripted(close=4), close=1 / 3)                                          # over 4 steps
    sent = run(motion, 9)
    assert np.allclose(sent[:, 7], [1, 1, 1, 0.5, 0, -0.5, -1, -1, -1]) and sent[:, 0].tolist() == [0.5, 0.5, 0.5, 0, 0, 0, 0.5, 0.5, 0.5]


def test_the_policy_is_shown_the_thing_and_the_goal_higher_by_the_height_knob_and_nothing_else_changed():
    policy = Scripted()
    motion, _ = made_up(policy, height=1.0)
    seen = policy.obs()
    run(motion, 1)
    moved = policy.shown[0] - seen
    assert np.allclose(moved[[28, 31, 38]], 0.015) and not np.delete(moved, [28, 31, 38]).any()


def test_a_hand_too_far_off_square_is_turned_by_the_wrist_while_the_arm_waits_and_only_until_the_touch():
    policy = Scripted(close=3, hand=turned_hand(30))                                             # fingers 30 degrees off the thing's faces; the touch is felt at step 6
    motion, _ = made_up(policy, square=1.0)
    first = run(motion, 5)
    assert (first[:, :6] == 0).all() and (first[:, 6] > 1).all()                                 # far off: the arm waits, the wrist turns as fast as the simulator lets it
    assert (run(motion, 5)[:, :7] == 0.5).all()                                                  # after the touch the hand is left alone
    motion, _ = made_up(policy, square=(45 - 28) / 45)                                           # allowed 28 degrees: 2 to turn
    near = run(motion, 2)
    assert (near[:, :6] == 0.5).all() and np.allclose(near[:, 6], np.radians(2) / 0.1, atol=1e-4)       # near: the arm goes on, the wrist turns by what is left
    motion, _ = made_up(policy, square=(45 - 31) / 45)
    assert (run(motion, 2)[:, :7] == 0.5).all()                                                  # within what is allowed: untouched


class Noting(Motion):
    """A motion that notes, at each control step, what the robot read, the steps since the touch and how stiff the fingers are."""

    def reset(self, s):
        super().reset(s)
        self.read, self.touch, self.stiff = [], [], []

    def __call__(self, obs):
        action = super().__call__(obs)
        self.read.append(np.array(obs).reshape(-1))
        self.touch.append(self.since)
        self.stiff.append(self.env.unwrapped.agent.robot._objs[0].active_joints[7].stiffness)
        return action


@pytest.mark.sim
def test_in_the_simulator_the_neutral_motion_is_the_unchanged_way_and_the_light_recorder_reads_what_the_full_one_does():
    env, full, policy = setup(JOB)
    s = seed("practice", JOB, 99_990)
    whole = rollout(env, full, Thing(policy, env, CUBE), s, LIMIT)
    light = Light(env)
    ok, felt = tried(env, light, Thing(policy, env, CUBE), s)
    thin = rollout(env, light, Motion(policy, env, CUBE, NEUTRAL), s, LIMIT)
    env.close()
    assert ok and whole["ok"] and thin["ok"] and thin["steps"] == whole["steps"]
    assert all(np.array_equal(thin[k], whole[k][::KEEP]) for k in ("q", "target", "joint_torque"))
    assert np.array_equal(felt, signature(whole["q"][::KEEP], whole["joint_torque"][::KEEP], whole["target"][::KEEP])) and felt[0] > 0.03


@pytest.mark.sim
def test_in_the_simulator_each_knob_does_to_the_robot_what_it_says():
    env, _, policy = setup(JOB)
    rec = Light(env)

    def go(i=99_990, **asked):
        """A try of the trained cube: did it work, what the robot read at each step, the step at which the touch was felt, the fingers' stiffness after each step."""
        motion = Noting(policy, env, CUBE, point(**asked))
        ok = tried(env, rec, motion, seed("practice", JOB, i))[0]
        return ok, np.array(motion.read), motion.touch.index(1), motion.stiff
    ok, plain, at, _ = go()
    gap = plain[:, 7] + plain[:, 8]
    grasped = int(np.flatnonzero(plain[:, 18] > 0.5)[0])                                        # entry 18: the simulator's own grasp flag
    assert ok and 0 <= at - grasped <= 2 and gap[at] < 0.05 < 0.07 < gap[at - 3]                # the touch is felt as the fingers close on the cube, not when they are told to

    ok, seen, c, _ = go(close=1.0)                                                              # the gripper's command over 10 steps, the arm waiting
    slow, start = seen[:, 7] + seen[:, 8], int(np.flatnonzero(gap < 0.075)[0])                  # start: the step at which the unchanged fingers are first seen closing
    assert ok and slow[start + 1] > gap[start + 1] + 0.008 and c > at and slow[c + 6] == pytest.approx(gap[at + 6], abs=0.003)       # slower to shut; the touch comes later; then they hold the same cube

    grip = []
    for share in (0.0, 1.0):                                                                    # shown 15 mm lower, then 15 mm higher
        ok, seen, c, _ = go(height=share)
        grip.append(np.median(seen[c + 2:c + 8, 21] - seen[c + 2:c + 8, 31]))                   # the hand above the thing's centre while it holds it
    assert grip[1] - grip[0] > 0.008

    unchanged = []
    for i in range(99_990, 99_994):                                                             # fingers square to the faces, whatever the start, and the cube still picked
        _, seen, c, _ = go(i)
        unchanged.append(abs(off_square(seen[c, 22:26], seen[c, 32:36])))
        ok, seen, c, _ = go(i, square=1.0)
        assert ok and abs(off_square(seen[c, 22:26], seen[c, 32:36])) < 4, i
    assert max(unchanged) > 15                                                                  # which the unchanged way's are not

    for share, delay in ((0.0, 0), (1.0, 12)):                                                  # clamp x 10, this many steps after the touch
        ok, seen, c, stiff = go(clamp=1.0, delay=share)
        assert stiff[c + delay - 1] == pytest.approx(1000.0) and stiff[c + delay] == pytest.approx(10_000.0)
    env.close()
