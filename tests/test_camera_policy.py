"""The camera Diffusion Policy in closed loop. Linux only (the policy's control mode needs Pinocchio), and
only where ManiSkill's source and a trained checkpoint are present, as in the laptop's WSL setup."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

MANISKILL = Path(os.environ.get("CATCH_MANISKILL", Path.home() / "work" / "ManiSkill"))
CKPT = Path(os.environ.get("CATCH_TEST_CKPT", MANISKILL / "examples/baselines/diffusion_policy/runs/spike/checkpoints/299.pt"))

pytestmark = [pytest.mark.sim,
              pytest.mark.skipif(sys.platform != "linux" or not CKPT.exists(), reason="needs Linux and a trained checkpoint")]


@pytest.fixture(scope="module")
def rig():
    from catch.camera_policy import CameraPolicy
    from catch.record import Recorder
    from catch.laptop import setup_rendering
    setup_rendering()                                  # software rendering when CATCH_SOFTWARE_RENDERING=1
    policy = CameraPolicy("PickCube-v1", "pd_ee_delta_pos", CKPT, MANISKILL, device="cpu")
    yield policy, Recorder(policy.env)
    policy.env.close()


def test_camera_policy_runs_in_closed_loop_until_the_time_limit(rig):
    from catch.policy import rollout
    policy, rec = rig
    e = rollout(policy.env, rec, policy, seed=1000, limit=20)
    assert int(e["steps"]) == 20 and not bool(e["ok"])          # a 300-iteration policy does not finish the job
    assert e["q"].shape == (100, 9) and e["joint_torque"].shape == (100, 7)
    assert e["action"].shape == (20, 4) and np.abs(e["action"]).max() <= 1.0
    assert np.abs(e["q"][-1] - e["q"][0]).max() > 0.01          # the arm moved


def test_camera_policy_repeats_exactly_with_the_same_seed(rig):
    from catch.policy import rollout
    policy, rec = rig
    a = rollout(policy.env, rec, policy, seed=1001, limit=12)
    b = rollout(policy.env, rec, policy, seed=1001, limit=12)
    assert np.array_equal(a["action"], b["action"]) and np.array_equal(a["q"], b["q"])


def test_each_seed_gives_a_different_start(rig):
    from catch.policy import rollout
    policy, rec = rig
    a = rollout(policy.env, rec, policy, seed=1002, limit=2)
    b = rollout(policy.env, rec, policy, seed=1003, limit=2)
    assert not np.array_equal(a["obj_pose"][0], b["obj_pose"][0])
