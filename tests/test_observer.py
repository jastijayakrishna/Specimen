import numpy as np
import pytest

from catch.sense.model import ArmModel
from catch.sense.observer import hand_wrench, momentum_observer, motor_effort

Q0 = np.array([0.0, 0.3, 0.0, -1.9, 0.0, 2.2, 0.8, 0.02, 0.02])


@pytest.fixture(scope="module")
def model():
    return ArmModel.load()


def test_motor_effort_is_pd_law_clipped_at_limit():
    q = np.zeros((1, 9)); qd = np.zeros((1, 7)); target = np.zeros((1, 9))
    target[0, 0], qd[0, 1], target[0, 2] = 0.01, 0.02, 1.0
    tau = motor_effort(q, qd, target, kp=1000.0, kd=100.0, limit=100.0)
    assert np.allclose(tau[0, :3], [10.0, -2.0, 100.0])


def simulate(model, tau_ext_fn, seconds=0.8, fine_dt=0.001, every=10):
    """Integrate the model's own dynamics under a soft PD and an outside torque.

    Like the simulator's joint-torque readout, row k holds the state at the end of
    step k and the mean joint torque applied during that step.
    """
    q, qd = Q0.copy(), np.zeros(7)
    out = {"q": [q.copy()], "qd": [qd.copy()], "tau": [np.zeros(7)]}
    acc = np.zeros(7)
    for k in range(int(seconds / fine_dt)):
        t = k * fine_dt
        target = Q0[:7] + 0.3 * np.sin(2.0 * t) * np.cos(np.arange(7))
        tau_m = 60.0 * (target - q[:7]) - 8.0 * qd
        M = model.mass_matrix(q[None])[0]
        bias = model.rnea(q[None], qd[None], np.zeros((1, 7)))[0]
        qdd = np.linalg.solve(M, tau_m + tau_ext_fn(t) - bias)
        qd = qd + qdd * fine_dt
        q[:7] = q[:7] + qd * fine_dt
        acc += tau_m
        if (k + 1) % every == 0:
            out["q"].append(q.copy()); out["qd"].append(qd.copy()); out["tau"].append(acc / every)
            acc = np.zeros(7)
    return {k: np.array(v) for k, v in out.items()}


def test_observer_recovers_a_step_of_outside_torque(model):
    step = np.array([2.0, -3.0, 1.0, 4.0, 0.5, -1.0, 0.3])
    log = simulate(model, lambda t: step if t >= 0.4 else np.zeros(7))
    est = momentum_observer(model, log["q"], log["qd"], log["tau"], dt=0.01, gain=50.0)
    assert np.abs(est[5:40]).max() < 0.02          # quiet before the step
    assert np.allclose(est[-10:].mean(axis=0), step, rtol=0.05, atol=0.05)


def test_observer_reads_zero_when_the_model_is_exact_and_nothing_touches(model):
    log = simulate(model, lambda t: np.zeros(7))
    est = momentum_observer(model, log["q"], log["qd"], log["tau"], dt=0.01, gain=50.0)
    assert np.abs(est).max() < 0.02


def test_hand_wrench_recovers_a_known_force_at_the_hand(model):
    q = np.tile(Q0, (3, 1))
    F = np.array([[1.0, -2.0, 5.0, 0.1, 0.2, -0.3]] * 3)
    tau = np.einsum("tij,ti->tj", model.jacobian(q), F)
    assert np.allclose(hand_wrench(model, q, tau), F, rtol=0.01, atol=1e-3)
