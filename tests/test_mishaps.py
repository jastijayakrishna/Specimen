import numpy as np
import pytest

pytestmark = pytest.mark.sim


@pytest.fixture(scope="module")
def rig():
    from catch.record import Recorder
    from catch.replay import Demos
    from catch.sim import make_env
    env = make_env("PickCube-v1")
    yield env, Recorder(env), Demos("PickCube-v1")
    env.close()


def test_drop_takes_the_held_cube_out_and_the_episode_fails(rig):
    from catch.replay import replay
    from catch.stress.mishaps import Drop
    env, rec, demos = rig
    e = replay(env, rec, demos, 0, mishap=Drop(np.random.default_rng(0)))
    row = int(e["mishap_row"])
    assert bool(e["mishap_applied"]) and e["grasp"][row - 1, 0]
    assert not e["grasp"][row + 2:, 0].any()           # out at once and never held again
    assert not e["success"][-1]
    assert e["obj_pose"][-1, 0, 2] < 0.03              # the cube ends on the table


def test_bump_moves_the_cube_3_to_5_cm_before_any_contact(rig):
    from catch.replay import replay
    from catch.stress.mishaps import Bump
    env, rec, demos = rig
    e = replay(env, rec, demos, 0, mishap=Bump(np.random.default_rng(0)))
    row = int(e["mishap_row"])
    assert bool(e["mishap_applied"])
    assert e["robot_contact_n"][:row].max() < 0.5
    moved = np.linalg.norm(e["obj_pose"][row + 1, 0, :2] - e["obj_pose"][row - 1, 0, :2])
    assert 0.029 <= moved <= 0.051


def test_clean_replay_logs_no_mishap(rig):
    from catch.replay import replay
    env, rec, demos = rig
    e = replay(env, rec, demos, 0)
    assert "mishap_applied" not in e and e["success"][-1]
