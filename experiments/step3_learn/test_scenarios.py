import numpy as np
import pytest

from catch.policy import make_policy_env
from catch.sim import rigid, task_objects
from experiments.step3_learn.scenarios import KINDS, World


class Still:
    def reset(self, seed):
        self.seed = seed

    def __call__(self, obs):
        return np.zeros((1, 8))


def state(env):
    body, joints = rigid(task_objects(env)[0]), env.unwrapped.agent.robot._objs[0].active_joints
    return {"mass": body.mass, "friction": body.collision_shapes[0].physical_material.dynamic_friction,
            "limits": np.array([j.force_limit for j in joints[:7]])}


@pytest.mark.sim
def test_each_change_does_to_the_simulator_what_its_log_says_and_nothing_else():
    env, seen = make_policy_env("PickCube-v1"), set()
    for seed in range(16):
        env.reset(seed=seed, options={"reconfigure": True})
        before = state(env)
        world = World(Still(), env, KINDS[seed % len(KINDS)], np.random.default_rng(seed))
        world.reset(seed)
        after, log = state(env), world.log()
        kind, factor = str(log["world"]), float(log["world_factor"])
        assert kind == KINDS[seed % len(KINDS)] and 0.02 <= factor <= 1 and world.policy.seed == seed
        assert after["mass"] == pytest.approx(before["mass"] / factor if kind == "heavy" else before["mass"])
        assert after["friction"] == pytest.approx(before["friction"] * factor if kind == "slippery" else before["friction"])
        weak = before["limits"].copy()
        if kind == "weak joint":
            weak[int(log["world_joint"])] *= factor
        assert after["limits"] == pytest.approx(weak)
        seen.add(kind)
    env.close()
    assert seen == set(KINDS)
