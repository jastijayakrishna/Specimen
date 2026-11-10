import numpy as np
import pytest

pytestmark = pytest.mark.sim


@pytest.fixture(scope="module")
def rig():
    from catch.policy import load_ppo_actor, make_policy_env
    from catch.record import Recorder
    env = make_policy_env("PickCube-v1")
    yield env, Recorder(env), load_ppo_actor("PickCube-v1")
    env.close()


def test_rollout_ends_one_second_after_success_and_records_every_physics_step(rig):
    from catch.policy import rollout
    env, rec, actor = rig
    e = rollout(env, rec, actor, seed=1000, limit=100)
    steps = int(e["steps"])
    assert bool(e["ok"]) and steps < 100
    assert e["success"][-20:].all() and not e["success"][-21]      # stopped exactly when success had held 1 s
    assert e["q"].shape == (5 * steps, 9) and e["joint_torque"].shape == (5 * steps, 7)
    assert e["action"].shape == (steps, 8)


def test_rollout_with_the_same_seed_is_bit_identical(rig):
    from catch.policy import rollout
    env, rec, actor = rig
    a = rollout(env, rec, actor, seed=1001, limit=100)
    b = rollout(env, rec, actor, seed=1001, limit=100)
    assert np.array_equal(a["q"], b["q"]) and np.array_equal(a["obj_pose"], b["obj_pose"])


def test_rollout_stops_at_the_time_limit_when_the_job_is_not_done(rig):
    from catch.policy import rollout
    env, rec, actor = rig
    e = rollout(env, rec, actor, seed=1000, limit=5)
    assert not bool(e["ok"]) and int(e["steps"]) == 5 and len(e["q"]) == 25


def test_the_policy_reacts_to_a_bump_instead_of_replaying_blindly(rig):
    from catch.policy import rollout
    from catch.stress.mishaps import Bump
    env, rec, actor = rig
    for i in range(10):                      # this fast policy often touches the cube before a bump can land
        bumped = rollout(env, rec, actor, seed=1002 + i, limit=100, mishap=Bump(np.random.default_rng(i)))
        if bool(bumped["mishap_applied"]):
            break
    assert bool(bumped["mishap_applied"])
    plain = rollout(env, rec, actor, seed=1002 + i, limit=100)
    row = int(bumped["mishap_row"])
    assert np.array_equal(plain["q"][:row], bumped["q"][:row])     # identical until the bump
    step = row // 5 + 2
    assert not np.array_equal(plain["action"][step], bumped["action"][step])   # then it reacts
