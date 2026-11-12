import numpy as np
import pytest

from catch.sim import rigid, task_objects
from catch.world import seed
from experiments.step2_recover.run import setup
from experiments.step8_pick.things import CLAMP_AFTER, DIALS, FIRST, FRICTION, HALF, JOB, MASS, THINGS, TRIES, Thing, attempt, things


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


def test_the_pause_holds_the_arm_still_only_after_the_gripper_is_told_to_close():
    class Closes(Still):
        def __init__(self):
            self.n = 0

        def __call__(self, obs):
            self.n += 1
            return np.array([[0.5] * 7 + [1.0 if self.n <= 3 else -1.0]])
    env = type("Env", (), {"unwrapped": type("U", (), {})()})()
    thing = Thing(Closes(), env, (1.0, 1.0, 0.02), (1, 2))
    thing.closing = 0                                       # as reset leaves it, without a simulator
    arm = [thing(None)[0, 0] for _ in range(7)]
    assert arm == [0.5, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5]       # open: untouched; then 2 steps of waiting; then as the policy says
    assert env.unwrapped.cube_half_size == 0.02


@pytest.mark.sim
def test_in_the_simulator_a_thing_is_as_heavy_slippery_and_large_as_asked_and_the_fingers_clamp_only_after_they_have_closed():
    env, rec, policy = setup(JOB)
    env.reset(seed=0, options={"reconfigure": True})
    body, fingers = rigid(task_objects(env)[0]), env.unwrapped.agent.robot._objs[0].active_joints[7:]
    mass, friction, stiffness = body.mass, body.collision_shapes[0].physical_material.dynamic_friction, fingers[0].stiffness
    class Closes(Still):
        def __call__(self, obs):
            return np.array([[0.0] * 7 + [-1.0]])
    thing = Thing(Closes(), env, (8.0, 0.25, 0.03), (3, 0))
    env.reset(seed=0, options={"reconfigure": True})
    thing.reset(0)
    body, fingers = rigid(task_objects(env)[0]), env.unwrapped.agent.robot._objs[0].active_joints[7:]
    grown = (0.03 / 0.02) ** 3                              # a larger cube of the same density is heavier before the factor
    assert body.mass == pytest.approx(mass * grown * 8, rel=1e-4)
    assert body.collision_shapes[0].physical_material.dynamic_friction == pytest.approx(friction * 0.25)
    for step in range(CLAMP_AFTER):
        assert [f.stiffness for f in fingers] == pytest.approx([stiffness] * 2)          # gentle while closing
        thing(None)
    assert [f.stiffness for f in fingers] == pytest.approx([stiffness * 3] * 2)         # then the clamp
    a, b = attempt(env, rec, policy, (1.0, 1.0, 0.02), DIALS[0], seed("practice", JOB, FIRST + 1)), attempt(env, rec, policy, (1.0, 1.0, 0.02), DIALS[0], seed("practice", JOB, FIRST + 1))
    env.close()
    assert a["ok"] and a["steps"] == b["steps"] and np.array_equal(a["q"], b["q"])       # the trained cube is picked, and a try repeats exactly
