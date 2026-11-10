import numpy as np
import pytest


def test_momentum_balance_is_zero_when_the_torque_explains_the_motion():
    from catch.sense.checks import momentum_balance_rms
    from catch.sense.model import ArmModel
    from catch.sense.observer import coriolis_transpose_times_qd
    model = ArmModel.load("panda")
    t = np.arange(200)[:, None] * 0.01
    q = np.zeros((200, 9))
    q[:, :7] = 0.3 * np.sin(2 * np.pi * 0.5 * t + np.arange(7))
    qd = np.zeros((200, 7))
    qd[:, :7] = 0.3 * 2 * np.pi * 0.5 * np.cos(2 * np.pi * 0.5 * t + np.arange(7))
    p = model.mass_times(q, qd)
    beta = coriolis_transpose_times_qd(model, q, qd)
    torque = np.zeros((200, 7))
    torque[1:] = (p[1:] - p[:-1]) / 0.01 - 0.5 * (beta[1:] + beta[:-1])   # exactly what the motion needs
    assert momentum_balance_rms(model, q, qd, torque, 0.01).max() < 1e-9
    assert momentum_balance_rms(model, q, qd, torque + 0.5, 0.01).min() > 0.49      # a wrong signal shows up


@pytest.mark.sim
def test_torque_readout_check_passes_on_the_cpu_simulator():
    from catch.sense.checks import torque_readout_check
    out = torque_readout_check("physx_cpu", num_envs=1)
    assert out["envs_without_contact"] == 1
    assert len(out["momentum_balance_rms_nm"]) == 7
    assert out["pass"] and max(out["momentum_balance_rms_nm"]) <= 0.1
    assert out["best_element"] == {"index": 3, "sign": 1}
