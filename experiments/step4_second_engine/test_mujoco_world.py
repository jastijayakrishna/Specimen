"""Acceptance tests of the MuJoCo world. Run from the repo root: .venv/Scripts/python.exe -m pytest experiments/step4_second_engine -q"""
import numpy as np
import pytest

from catch.policy import load_ppo_actor, rollout
from catch.record import Recorder
from catch.sense.checks import PASS_NM, momentum_balance_rms
from catch.sense.errors import FULLY_CLOSED_M, sense
from catch.sense.model import model_for_job
from catch.sense.observer import hand_wrench, momentum_observer
from catch.stress.mishaps import Bump, Drop
from catch.truth import contact_state
from catch.world import ARM_FORCE_LIMIT, CONTACT_N, OBSERVER_GAIN, SIM_DT, SIM_HZ, seed
from experiments.step4_second_engine.mujoco_world import JOB, MujocoWorld

pytestmark = pytest.mark.sim
LIMIT = 100           # control steps, as in experiments/step1_detect/policy_record.py
ROWS = ("q", "qd", "target", "joint_torque", "fingertip_force", "robot_contact_n", "grasp", "obj_contact_n")
SCORED = set(ROWS) | {"success", "ok", "steps", "seed", "mishap_applied", "mishap_row"}     # every key experiments/step1_detect/policy_eval.py reads


@pytest.fixture(scope="module")
def world():
    w = MujocoWorld()
    yield w
    w.close()


@pytest.fixture(scope="module")
def policy():
    return load_ppo_actor(JOB)


@pytest.fixture(scope="module")
def model():
    return model_for_job(JOB)


class Pattern:
    """A fixed 2 s action pattern in free space with the gripper open; `shape` maps the swing's cosine to arm actions."""

    def __init__(self, shape):
        self.shape = shape

    def reset(self, seed):
        pass

    def __call__(self, obs):
        actions = np.ones((40, 8), dtype=np.float32)
        actions[:, :7] = self.shape(np.cos(2 * np.pi * np.arange(40)[:, None] / 20 + np.arange(7)))
        return actions


def balance(world, model, shape):
    e = rollout(world, world, Pattern(shape), 0, 40)
    assert e["robot_contact_n"].max() < CONTACT_N
    return e, momentum_balance_rms(model, e["q"], e["qd"][:, :7], e["joint_torque"], SIM_DT)


def test_the_joint_torque_explains_the_arms_change_of_momentum_in_a_free_swing(world, model):
    e, rms = balance(world, model, lambda c: 0.4 * c)             # the swing of catch.sense.checks.torque_readout_check
    assert (rms <= PASS_NM).all(), rms
    weight = 9.81 * world.m.body_mass[world.objects[0].id]
    assert np.allclose(e["obj_contact_n"][10:], weight, rtol=0.01)        # meanwhile the cube presses on the table with its weight


def test_the_joint_torque_explains_it_too_when_the_drives_hit_their_force_limit(world, model):
    e, rms = balance(world, model, np.sign)                       # full-size steps back and forth
    assert np.abs(e["joint_torque"]).max() > 0.9 * ARM_FORCE_LIMIT and (rms <= PASS_NM).all(), rms


def test_a_known_5_newton_force_at_the_hand_is_read_back_within_half_a_newton(world, model):
    push = np.array([3.0, 0.0, 4.0])
    world.reset(0, {"reconfigure": True})
    world.start()
    world.d.xfrc_applied[world.tcp.id, :3] = push
    hold = np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    for _ in range(20):
        world.step(hold)
    e = world.episode()
    est = momentum_observer(model, e["q"], e["qd"], e["joint_torque"], SIM_DT, OBSERVER_GAIN)
    force = hand_wrench(model, e["q"], est)[SIM_HZ // 2:, :3]
    assert np.abs(force - push).max() < 0.5, np.abs(force - push).max()


def test_fingers_that_close_on_nothing_stop_at_their_limit(world):
    world.reset(0, {"reconfigure": True})
    world.start()
    for _ in range(10):
        world.step(np.array([0, 0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
    assert abs(world.episode()["q"][-1, 7:].sum()) < FULLY_CLOSED_M


def test_the_first_observation_equals_maniskills_for_the_same_seed(world):
    for i in range(5):
        obs, _ = world.reset(seed("gate", JOB, i), {"reconfigure": True})
        assert np.allclose(obs, world.ms.unwrapped.get_obs()[0].numpy(), atol=1e-5), i


def test_the_same_seed_twice_gives_the_same_episode(world, policy):
    s = seed("gate", JOB, 0)
    a, b = (rollout(world, world, policy, s, LIMIT, mishap=Drop(np.random.default_rng(s + 1))) for _ in range(2))
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def test_an_episode_has_the_keys_shapes_and_dtypes_of_a_physx_episode_that_scoring_reads(world, policy, model):
    s = seed("gate", JOB, 0)
    e = rollout(world, world, policy, s, LIMIT, mishap=Drop(np.random.default_rng(s + 1)))
    physx = rollout(world.ms, Recorder(world.ms), policy, s, LIMIT, mishap=Drop(np.random.default_rng(s + 1)))
    assert SCORED <= set(e) <= set(physx)
    for k in e:
        assert np.asarray(e[k]).dtype == np.asarray(physx[k]).dtype and np.shape(e[k])[1:] == np.shape(physx[k])[1:], k
    rows = 5 * int(e["steps"])
    assert len(e["success"]) == e["steps"] and all(len(e[k]) == rows for k in ROWS)
    felt = sense(e, model, 1, np.random.default_rng(0))
    assert all(len(v) == rows and np.isfinite(v).all() for v in felt.values())
    assert contact_state(e["robot_contact_n"], e["grasp"], e["obj_contact_n"]).shape == (rows,)


class Watched:
    """Wraps a mishap and notes how far the cube moved in the control step it fired."""

    def __init__(self, mishap):
        self.mishap, self.log = mishap, mishap.log

    def before_control_step(self, rec, k):
        fired, cube = self.mishap.row is not None, rec.d.qpos[9:12].copy()
        self.mishap.before_control_step(rec, k)
        if not fired and self.mishap.row is not None:
            self.moved = rec.d.qpos[9:12] - cube


def test_a_bump_shifts_the_cube_sideways_before_any_touch_and_a_drop_takes_it_out_of_the_fingers(world, policy):
    s = seed("gate", JOB, 0)
    bump, drop = (Watched(m(np.random.default_rng(s + 1))) for m in (Bump, Drop))
    e = rollout(world, world, policy, s, LIMIT, mishap=bump)
    assert e["mishap_applied"] and e["robot_contact_n"][:e["mishap_row"]].max() < CONTACT_N
    assert 0.03 <= np.linalg.norm(bump.moved[:2]) <= 0.05 and abs(bump.moved[2]) < 1e-6
    e = rollout(world, world, policy, s, LIMIT, mishap=drop)
    row = int(e["mishap_row"])
    assert e["mishap_applied"] and e["grasp"][row - 1, 0] and not e["grasp"][row:row + 5].any()
    assert np.allclose(drop.moved, [0, 0, -Drop.DOWN_M], atol=1e-6)
    assert (e["obj_contact_n"][row:row + SIM_HZ // 2, 0] >= CONTACT_N).any()         # it fell onto the table


def test_the_policy_succeeds_in_at_least_60_percent_of_50_clean_runs(world, policy):
    ok = [bool(rollout(world, world, policy, seed("gate", JOB, i), LIMIT)["ok"]) for i in range(50)]
    assert np.mean(ok) >= 0.6, np.mean(ok)
