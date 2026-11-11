import numpy as np
import pytest

from experiments.step2_recover.fixes import FIXES

pytestmark = pytest.mark.sim
JOB = "PickCube-v1"


@pytest.fixture(scope="module")
def rig():
    from catch.policy import load_ppo_actor, make_policy_env
    from catch.record import Recorder
    from catch.sense.model import model_for_job
    env = make_policy_env(JOB)
    yield env, Recorder(env), load_ppo_actor(JOB), model_for_job(JOB)
    env.close()


def play(rig, fix, steps):
    """The hand before and after one fix that starts `steps` control steps into the policy's run, and the actions."""
    env, rec, policy, model = rig
    obs, _ = env.reset(seed=1000, options={"reconfigure": True})
    rec.start()
    for _ in range(steps):
        obs = env.step(policy(obs)[0])[0]
    hand = lambda: np.array(env.unwrapped.agent.tcp.pose.p[0])
    start, actions = hand(), []
    for action in FIXES[fix](rec, model):
        env.step(action)
        actions.append(action)
    return start, hand(), np.array(actions)


@pytest.mark.parametrize("steps", [12, 25])
def test_lift_raises_the_hand_ten_centimetres_straight_up_with_the_gripper_open(rig, steps):
    start, end, actions = play(rig, "lift", steps)
    assert abs(end[2] - start[2] - 0.10) < 0.015
    assert np.linalg.norm(end[:2] - start[:2]) < 0.02
    assert len(actions) == 15 and (actions[:, 7] == 1).all()


@pytest.mark.parametrize("steps", [12, 25])
def test_home_brings_the_arm_joints_back_to_where_the_run_started(rig, steps):
    _, rec, _, _ = rig
    _, _, actions = play(rig, "home", steps)
    assert np.abs(rec.rows["q"][-1][:7] - rec.rows["q"][0][:7]).max() < 0.02
    assert 0 < len(actions) <= 40 and (actions[:, 7] == 1).all() and np.abs(actions).max() <= 1
