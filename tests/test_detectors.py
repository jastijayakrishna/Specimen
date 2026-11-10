import numpy as np
import pytest

from catch.detectors.catch_net import CatchDetector
from catch.detectors.features import command_features, feel_features
from catch.detectors.physics_checks import CHANNELS, PhysicsChecks
from catch.truth import FREE, HOLDING


def sensed(T=320, hold_from=100, open_from=240, lost_at=None, close_from=80, seed=0, noise=0.01):
    """A made-up episode: the gripper closes, holds an object, then opens and lets go.

    With lost_at, the object vanishes then, while the gripper is still commanded closed.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(T)
    close = (idx >= close_from) & (idx < open_from)
    holding = (idx >= hold_from) & (idx < (open_from if lost_at is None else lost_at))
    width = np.where(holding, 0.04, np.where(close, 0.0, 0.08)) + rng.normal(0, 1e-4, T)
    force = rng.normal(0, noise, (T, 6))
    force[holding, 2] -= 3.0                                  # the object's weight
    t = idx[:, None] * 0.01
    s = {"force": force, "tau_ext": rng.normal(0, noise, (T, 7)), "width": width,
         "tips": np.where(holding[:, None], 20.0, 0.0) + rng.normal(0, noise, (T, 2)),
         "grasped": holding.copy(), "close_cmd": close,
         "cmd_pos": np.concatenate([0.1 * t, 0 * t, 0.2 + 0 * t], axis=1),
         "q": np.zeros((T, 7)), "target": np.zeros((T, 7))}
    state = np.where(holding, HOLDING, FREE).astype(np.int8)
    return s, state


def test_feature_windows_have_one_row_per_time_step():
    s, _ = sensed()
    assert feel_features(s).shape[0] == 320 and command_features(s).shape[0] == 320


def test_gripper_only_features_ignore_arm_forces():
    a, _ = sensed(seed=0)
    b, _ = sensed(seed=0)
    b["force"] += 5.0
    b["tau_ext"] += 5.0
    assert np.allclose(feel_features(a, use_arm=False), feel_features(b, use_arm=False))
    assert not np.allclose(feel_features(a), feel_features(b))


@pytest.fixture(scope="module")
def detector():
    train = [sensed(seed=i, hold_from=90 + 3 * i, open_from=230 + 2 * i) for i in range(12)]
    return CatchDetector(seed=0, epochs=30).fit(train)


def test_catch_reads_the_contact_state_from_feel(detector):
    s, state = sensed(seed=50)
    felt, _ = detector.probs(s)
    assert (felt.argmax(axis=1) == state)[30:].mean() > 0.95


def test_catch_scores_an_unexplained_loss_far_above_a_normal_run(detector):
    normal, _ = sensed(seed=51)
    dropped, _ = sensed(seed=52, lost_at=180)                 # the object vanishes with no open command
    assert detector.score(dropped)[180:210].max() > detector.score(normal).max() + 1.0
    assert detector.name(dropped, 195) == "drop"


def test_expectation_can_be_learned_from_a_different_job_than_feeling():
    """Feeling is shared physics; what to expect is the job's own script."""
    physics = [sensed(seed=i, hold_from=90 + 3 * i, open_from=230 + 2 * i) for i in range(12)]
    late_job = [sensed(seed=100 + i, close_from=150, hold_from=165 + i, open_from=280) for i in range(12)]
    generic = CatchDetector(seed=0, epochs=30).fit(physics)
    adapted = CatchDetector(seed=0, epochs=30).fit(physics, expect_runs=[s for s, _ in late_job])   # no truth labels
    run, _ = sensed(seed=200, close_from=150, hold_from=170, open_from=280)
    assert adapted.score(run).max() < generic.score(run).max()      # the late grasp is no surprise to the adapted one
    lost, _ = sensed(seed=201, close_from=150, hold_from=170, open_from=280, lost_at=230)
    assert adapted.score(lost)[230:260].max() > adapted.score(run).max() + 1.0


def test_hand_force_only_features_ignore_joint_torques():
    a, _ = sensed(seed=0)
    b, _ = sensed(seed=0)
    b["tau_ext"] += 5.0
    assert np.allclose(feel_features(a, use_torque=False), feel_features(b, use_torque=False))


def test_catch_never_looks_ahead(detector):
    a, _ = sensed(seed=53)
    b, _ = sensed(seed=53, lost_at=180)
    assert np.allclose(detector.score(a)[:180], detector.score(b)[:180])


def test_physics_checks_fire_on_empty_fingers_after_a_grasp():
    checks = PhysicsChecks().fit([sensed(seed=i)[0] for i in range(5)])
    normal, _ = sensed(seed=60)
    dropped, _ = sensed(seed=61, lost_at=180)
    assert checks.score(dropped)[180:220].max() > 5 * checks.score(normal).max()
    assert checks.name(dropped, 210) == "drop"
    assert len(CHANNELS) == 4


def test_physics_checks_never_look_ahead():
    checks = PhysicsChecks().fit([sensed(seed=i)[0] for i in range(5)])
    a, _ = sensed(seed=62)
    b, _ = sensed(seed=62, lost_at=180)
    assert np.allclose(checks.score(a)[:180], checks.score(b)[:180])


def test_the_same_seed_gives_the_same_detector_whatever_ran_before_it():
    import torch
    train = [sensed(seed=i, hold_from=90 + 3 * i, open_from=230 + 2 * i) for i in range(4)]
    probe, _ = sensed(seed=50)
    torch.manual_seed(123)
    first = CatchDetector(seed=0, epochs=2).fit(train).score(probe)
    torch.rand(1000)                                    # other work in the same process used random numbers
    second = CatchDetector(seed=0, epochs=2).fit(train).score(probe)
    assert np.array_equal(first, second)


def test_detector_networks_run_on_one_thread_so_that_numbers_repeat_exactly(detector):
    import torch
    torch.set_num_threads(4)                            # another library changed the setting
    detector.score(sensed(seed=50)[0])
    assert torch.get_num_threads() == 1
