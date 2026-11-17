import numpy as np
import pytest

from catch.sim import rigid, task_objects
from catch.world import seed
from experiments.step2_recover.run import setup
from catch.policy import rollout
from experiments.step2_recover.run import LIMIT
from experiments.step8_pick.things import DIALS, FIRST, FRICTION, HALF, JOB, MASS, THINGS, TRIES, Thing, attempt, things


class Still:
    def reset(self, s):
        pass

    def __call__(self, obs):
        return np.array([[0.5] * 7 + [1.0]])


def test_the_bank_s_things_are_the_same_every_time_and_spread_over_their_ranges():
    a, b = things(), things()
    assert np.array_equal(a, b) and a.shape == (THINGS, 3)
    for column, (low, high) in zip(a.T, (MASS, FRICTION, HALF)):
        assert low <= column.min() and column.max() <= high and column.max() - column.min() > 0.6 * (high - low) * (0.5 if low < 0.1 or high > 10 else 1)


def test_the_first_setting_is_the_unchanged_policy_and_every_setting_is_there_once():
    assert DIALS[0] == (1, 0) and len(set(DIALS)) == len(DIALS) == 10


def test_the_try_seeds_are_new_and_never_shared_between_things():
    seeds = [seed("practice", JOB, FIRST + 1 + t * TRIES + n) for t in range(THINGS) for n in range(TRIES)]
    assert len(set(seeds)) == THINGS * TRIES and FIRST >= 70_000


def test_the_robot_feels_a_touch_only_when_its_fingers_stand_short_of_where_they_were_sent_for_two_steps_and_have_all_but_stopped():
    fingers = [type("Finger", (), {"drive_target": np.array([0.0])})() for _ in range(2)]
    robot = type("Robot", (), {"active_joints": [None] * 7 + fingers})()
    env = type("Env", (), {"unwrapped": type("U", (), {"agent": type("A", (), {"robot": type("R", (), {"_objs": [robot]})()})()})()})()
    thing, obs = Thing(Still(), env, (1.0, 1.0, 0.02)), np.zeros(42, dtype=np.float32)
    thing.gap = thing.short = 0.0                           # as reset leaves it, without a simulator

    def felt(gap):
        obs[7:9] = gap / 2
        return thing.touching(obs)
    assert not felt(0.08)                                   # open and at rest, just sent shut: they have not moved yet, but a step ago is unknown
    assert not felt(0.06) and not felt(0.045)               # closing: still moving
    assert felt(0.0448) and felt(0.0448)                    # stopped 4.5 cm apart though sent shut: something is between them
    for finger in fingers:
        finger.drive_target = np.array([0.04])
    assert not felt(0.0448)                                 # sent open again: not holding
    for finger in fingers:
        finger.drive_target = np.array([0.0105])
    assert not felt(0.044)                                  # turning round: told to close a little while opening; short of the target for this step only
    for finger in fingers:
        finger.drive_target = np.array([-0.01])             # sent past shut, as the gripper's command of -1 does
    assert not felt(0.02) and not felt(0.0) and not felt(0.0)                    # shut on nothing
    assert env.unwrapped.cube_half_size == 0.02


@pytest.mark.sim
def test_in_the_simulator_a_thing_is_as_heavy_slippery_and_large_as_asked_and_a_try_repeats_exactly():
    env, rec, policy = setup(JOB)
    env.reset(seed=0, options={"reconfigure": True})
    body, fingers = rigid(task_objects(env)[0]), env.unwrapped.agent.robot._objs[0].active_joints[7:]
    mass, friction, stiffness = body.mass, body.collision_shapes[0].physical_material.dynamic_friction, fingers[0].stiffness
    thing = Thing(Still(), env, (8.0, 0.25, 0.03), (3, 0))
    env.reset(seed=0, options={"reconfigure": True})
    thing.reset(0)
    body, fingers = rigid(task_objects(env)[0]), env.unwrapped.agent.robot._objs[0].active_joints[7:]
    grown = (0.03 / 0.02) ** 3                              # a larger cube of the same density is heavier before the factor
    assert body.mass == pytest.approx(mass * grown * 8, rel=1e-4)
    assert body.collision_shapes[0].physical_material.dynamic_friction == pytest.approx(friction * 0.25)
    assert [f.stiffness for f in fingers] == pytest.approx([stiffness] * 2)              # no clamp before a touch
    a, b = attempt(env, rec, policy, (1.0, 1.0, 0.02), DIALS[0], seed("practice", JOB, FIRST + 1)), attempt(env, rec, policy, (1.0, 1.0, 0.02), DIALS[0], seed("practice", JOB, FIRST + 1))
    env.close()
    assert a["ok"] and a["steps"] == b["steps"] and np.array_equal(a["q"], b["q"])       # the trained cube is picked, and a try repeats exactly


@pytest.mark.sim
def test_in_the_simulator_the_fingers_stay_soft_until_they_are_on_the_cube_and_the_felt_touch_never_comes_before_the_simulator_s_grasp():
    env, rec, policy = setup(JOB)
    seen = []

    class Watched(Thing):
        def __call__(self, obs):
            fingers, o = self.env.unwrapped.agent.robot._objs[0].active_joints[7:], np.asarray(obs).reshape(-1)
            action = super().__call__(obs)
            seen.append((self.held, bool(o[18] > 0.5), float(o[7] + o[8]), fingers[0].stiffness))      # entry 18: the simulator's own grasp flag
            return action
    e = rollout(env, rec, Watched(policy, env, (1.0, 1.0, 0.02), (3, 0)), seed("practice", JOB, FIRST + 1), LIMIT)
    env.close()
    held, grasped, gap, after = (np.array(column) for column in zip(*seen))
    first, flag, soft = int(np.flatnonzero(held)[0]), int(np.flatnonzero(grasped)[0]), after[0]
    assert e["ok"] and (after[:first] == soft).all() and after[first] == pytest.approx(3 * soft)       # soft until the touch, then the clamp
    assert 0 <= first - flag <= 3                           # never before the simulator's own grasp, and within 0.15 s of it
    assert 0.03 < gap[first] < 0.05                         # and the fingers are on the 4 cm cube by then, not still open
