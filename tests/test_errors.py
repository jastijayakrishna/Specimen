import numpy as np
import pytest

from catch.sense.errors import lag, sense
from catch.sense.model import ArmModel
from catch.sense.observer import momentum_observer

Q0 = np.array([0.0, 0.3, 0.0, -1.9, 0.0, 2.2, 0.8, 0.02, 0.02])


def fake_episode(T=120, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)[:, None] * 0.01
    q = np.tile(Q0, (T, 1))
    q[:, :7] += 0.1 * np.sin(3 * t + np.arange(7))
    qd = np.zeros((T, 9))
    qd[:, :7] = 0.3 * np.cos(3 * t + np.arange(7))
    target = q.copy()
    target[:, 7:] = -0.01
    return {"q": q, "qd": qd, "target": target, "joint_torque": rng.normal(0, 1, (T, 7)),
            "fingertip_force": np.abs(rng.normal(5, 1, (T, 2)))}


@pytest.fixture(scope="module")
def model():
    return ArmModel.load()


def test_lag_shifts_rows_and_repeats_the_first():
    x = np.arange(5.0)
    assert lag(x, 2).tolist() == [0, 0, 0, 1, 2]


def test_lag_longer_than_the_signal_keeps_the_signals_length():
    assert lag(np.arange(1.0, 4.0), 5).tolist() == [1, 1, 1]


def test_a_run_shorter_than_the_feature_windows_still_gets_one_row_of_features_per_step(model):
    from catch.detectors.features import command_features, feel_features
    s = sense(fake_episode(T=15), model, k=0, rng=np.random.default_rng(0))
    assert feel_features(s).shape[0] == 15 and command_features(s).shape[0] == 15


def test_level_zero_is_the_clean_observer_one_row_late(model):
    e = fake_episode()
    s = sense(e, model, k=0, rng=np.random.default_rng(0))
    clean = momentum_observer(model, e["q"], e["qd"], e["joint_torque"], 0.01, 50.0)
    assert np.allclose(s["tau_ext"][1:], clean[:-1])
    assert np.allclose(s["width"][5:], (e["q"][:, 7] + e["q"][:, 8])[:-5])


def test_higher_level_means_larger_error(model):
    e = fake_episode()
    clean = sense(e, model, 0, np.random.default_rng(0))["tau_ext"]
    err = [np.abs(sense(e, model, k, np.random.default_rng(1))["tau_ext"] - clean).mean() for k in (1, 4)]
    assert 0 < err[0] < err[1]


def test_sensing_never_looks_ahead(model):
    """Changing the future must not change what was felt in the past."""
    a, b = fake_episode(), fake_episode()
    b["joint_torque"][80:] += 5.0
    b["q"][80:, :7] += 0.05
    sa, sb = sense(a, model, 2, np.random.default_rng(3)), sense(b, model, 2, np.random.default_rng(3))
    for key in ("tau_ext", "force", "width", "tips", "grasped", "cmd_pos"):
        assert np.allclose(sa[key][:80], sb[key][:80]), key


def test_grasped_flag_needs_a_close_command_and_fingers_stopped_short(model):
    e = fake_episode()
    s = sense(e, model, 0, np.random.default_rng(0))
    assert s["grasped"][40:].all()            # closed, still, 4 cm apart
    e["q"][:, 7:] = 0.0                       # fingers fully closed: nothing between them
    assert not sense(e, model, 0, np.random.default_rng(0))["grasped"].any()
    e = fake_episode()
    e["target"][:, 7:] = 0.04                 # open command
    assert not sense(e, model, 0, np.random.default_rng(0))["grasped"].any()
