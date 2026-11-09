"""From raw joint signals to what the robot feels: motor effort, outside torque, force at the hand.

The momentum observer (De Luca et al. 2006; Haddadin et al. 2017) compares how the
arm's momentum actually changed with how the motors alone should have changed it.
The difference is the torque that something outside the robot applied. It needs
no acceleration estimate.
"""
import numpy as np

from catch.sense.model import N_ARM
from catch.world import ARM_FORCE_LIMIT, ARM_KD, ARM_KP


def motor_effort(q, qd, target, kp=ARM_KP, kd=ARM_KD, limit=ARM_FORCE_LIMIT):
    """The motor law: stiffness x error - damping x speed, clipped. (T, 7).

    Only an approximation of the torque the simulator applies (its drives are integrated
    implicitly); detectors use the measured joint torque instead (amendment A7).
    """
    q, qd, target = (np.asarray(x, dtype=float) for x in (q, qd, target))
    return np.clip(kp * (target[:, :N_ARM] - q[:, :N_ARM]) - kd * qd[:, :N_ARM], -limit, limit)


def coriolis_transpose_times_qd(model, q, qd, h=1e-4):
    """C(q, qd)^T qd = (dM/dt) qd - C qd, with dM/dt taken along the motion."""
    q, qd = np.asarray(q, dtype=float), np.asarray(qd, dtype=float)
    step = np.zeros_like(q)
    step[:, :N_ARM] = h * qd
    mdot_qd = (model.mass_times(q + step, qd) - model.mass_times(q - step, qd)) / (2 * h)
    return mdot_qd - model.rnea(q, qd, np.zeros_like(qd))


def momentum_observer(model, q, qd, joint_torque, dt, gain):
    """Estimated outside torque on the 7 arm joints, (T, 7). Causal: row k uses rows <= k.

    Row k of joint_torque is the torque the joints applied during the step that
    ends at row k, which is what a joint-torque sensor (and the simulator's
    joint-force readout) reports.
    """
    q, qd, tau = (np.asarray(x, dtype=float) for x in (q, qd, joint_torque))
    qd = qd[:, :N_ARM]
    p = model.mass_times(q, qd)
    beta = coriolis_transpose_times_qd(model, q, qd)
    est = np.zeros_like(p)
    integral = np.zeros(N_ARM)
    for k in range(1, len(p)):
        integral += (tau[k] + 0.5 * (beta[k - 1] + beta[k]) + est[k - 1]) * dt
        est[k] = gain * (p[k] - p[0] - integral)
    return est


def hand_wrench(model, q, tau_ext, damping=1e-8):
    """Force (3) and torque (3) at the hand that explain tau_ext, base frame. (T, 6).

    Uses the dynamically consistent pseudoinverse of J^T, so torques that only
    move the elbow (the arm's spare degree of freedom) are left out.
    """
    J = model.jacobian(q)
    Minv = np.linalg.inv(model.mass_matrix(q))
    JMinv = J @ Minv
    lam_inv = JMinv @ J.transpose(0, 2, 1) + damping * np.eye(6)
    return np.linalg.solve(lam_inv, (JMinv @ np.asarray(tau_ext, dtype=float)[..., None]))[..., 0]
