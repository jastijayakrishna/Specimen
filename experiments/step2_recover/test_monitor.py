from types import SimpleNamespace

import numpy as np
import pytest

from catch.detectors.catch_net import CatchDetector
from catch.detectors.physics_checks import PhysicsChecks
from catch.score import first_alarm
from catch.sense.errors import sense
from catch.sense.model import ArmModel
from catch.truth import FREE, HOLDING
from experiments.step2_recover.monitor import Monitor, Stepwise, Timer, padded

T, CLOSE_AT, LIMIT_ROWS = 200, 60, 250
Q0 = np.array([0.0, 0.3, 0.0, -1.9, 0.0, 2.2, 0.8, 0.04, 0.04])


def run(seed, lost_at=T):
    """A made-up recorded run: the arm sways and the gripper closes on a 4 cm cube. The cube vanishes at lost_at."""
    rng = np.random.default_rng(seed)
    idx = np.arange(T)
    t = idx[:, None] * 0.01
    holding = (idx >= CLOSE_AT) & (idx < lost_at)
    q, qd = np.tile(Q0, (T, 1)), np.zeros((T, 9))
    q[:, :7] += 0.1 * np.sin(3 * t + np.arange(7))
    qd[:, :7] = 0.3 * np.cos(3 * t + np.arange(7))
    q[:, 7:] = np.where(holding, 0.02, np.where(idx < CLOSE_AT, 0.04, 0.0))[:, None]
    target = q + 0.05 * (idx[:, None] > 10)           # the moving arm trails its target: the padding looks like a jam
    target[:, 7:] = np.where(idx < CLOSE_AT, 0.04, -0.01)[:, None]
    e = {"q": q, "qd": qd, "target": target, "joint_torque": rng.normal(0, 1, (T, 7)),
         "fingertip_force": holding[:, None] * np.abs(rng.normal(5, 1, (T, 2)))}
    return e, np.where(holding, HOLDING, FREE)


@pytest.fixture(scope="module")
def monitor():
    model = ArmModel.load()
    train = [(sense(e, model, 1, np.random.default_rng(i)), state) for i, (e, state) in enumerate(map(run, range(8)))]
    grip = CatchDetector(use_arm=False, epochs=20).fit(train)
    physics = PhysicsChecks().fit([s for s, _ in train])
    return Monitor(model, grip, physics, max(grip.score(s).max() for s, _ in train),
                   max(physics.score(s).max() for s, _ in train), LIMIT_ROWS)


def test_a_padded_prefix_is_sensed_exactly_as_the_same_rows_of_the_padded_whole_run():
    model = ArmModel.load()
    e, _ = run(0)
    whole = sense(padded(e, LIMIT_ROWS), model, 1, np.random.default_rng(3))
    for n in (1, 37, 150):
        part = sense(padded({k: v[:n] for k, v in e.items()}, LIMIT_ROWS), model, 1, np.random.default_rng(3))
        for key in whole:
            assert np.array_equal(part[key][:n], whole[key][:n]), (n, key)


def test_the_stepwise_model_gives_sense_the_same_rows_as_the_arm_model_itself():
    model = ArmModel.load()
    fast = Stepwise(model)
    fast.reset()
    e, _ = run(1, lost_at=120)
    whole = sense(padded(e, LIMIT_ROWS), model, 1, np.random.default_rng(3))
    for n in (5, 10, 100, 105, T):
        fast.begin(n)
        part = sense(padded({k: v[:n] for k, v in e.items()}, LIMIT_ROWS), fast, 1, np.random.default_rng(3))
        for key in whole:
            assert np.array_equal(part[key][:n], whole[key][:n]), (n, key)


def test_the_alarm_found_step_by_step_is_the_first_alarm_of_an_offline_pass_over_the_finished_padded_run(monitor):
    for seed, lost_at in ((20, 120), (21, 170), (22, T)):
        e, _ = run(seed, lost_at)
        monitor.reset(seed)
        for n in range(0, T + 1, 5):                                  # one check per control step, as in the loop
            online = monitor.check(SimpleNamespace(rows={k: list(v[:n]) for k, v in e.items()}))
            if online:
                break
        s = sense(padded(e, LIMIT_ROWS), monitor.model.model, 1, np.random.default_rng(monitor.seed))
        a, b = monitor.grip.score(s) / monitor.ta, monitor.physics.score(s) / monitor.tb
        row = first_alarm(np.maximum(a, b)[:T], 1.0)
        if lost_at == T:
            assert online is None and row is None
        else:
            assert row >= lost_at
            assert online == (row, (monitor.grip if a[row] >= b[row] else monitor.physics).name(s, row))


def test_the_timer_alarms_at_its_control_step_whatever_the_arm_feels():
    rec = SimpleNamespace(rows={"q": [0] * 10}, ctrl={"action": [0] * 2})
    timer = Timer(3)
    assert timer.check(rec) is None
    rec.rows["q"] += [0] * 5
    rec.ctrl["action"].append(0)
    assert timer.check(rec) == (15, "timeout")
