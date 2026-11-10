"""Step-0 checks that run unchanged on either simulator: the CPU one on the laptop, the GPU one on Colab."""
import numpy as np

from catch.sense.model import model_for_job
from catch.sense.observer import coriolis_transpose_times_qd
from catch.world import CONTACT_N, CTRL_HZ, SIM_DT

TORQUE_ELEMENT = 3        # which of a link's six incoming joint-force numbers is the joint torque (A7)
PASS_NM = 0.1


def momentum_balance_rms(model, q, qd, joint_torque, dt, skip=5):
    """Per-joint RMS (Nm) of what the joint torque leaves unexplained in the arm's change of momentum.

    With nothing touching the arm this is zero when the torque signal is right. Row k of joint_torque is
    the torque applied during the step that ends at row k. The first `skip` rows are left out.
    """
    p = model.mass_times(q, qd)
    beta = coriolis_transpose_times_qd(model, q, qd)
    unexplained = (p[1:] - p[:-1]) / dt - (joint_torque[1:] + 0.5 * (beta[1:] + beta[:-1]))
    return np.sqrt((unexplained[skip:] ** 2).mean(axis=0))


def torque_readout_check(backend: str, num_envs: int, job: str = "PickCube-v1", seconds: float = 2.0) -> dict:
    """Swing the arm gently in free space and test the joint-torque readout against the momentum balance.

    Also tries every element and sign of the six-number readout, so a simulator that orders them
    differently is identified in the same run.
    """
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import torch

    env = gym.make(job, obs_mode="none", control_mode="pd_joint_delta_pos", sim_backend=backend, num_envs=num_envs)
    env.reset(seed=0)
    u = env.unwrapped
    robot = u.agent.robot
    names = [link.name for link in robot.links]
    rows = {"q": [], "qd": [], "readout": [], "contact": []}

    def after_physics_step():
        if u.gpu_sim_enabled:
            u.scene._gpu_fetch_all()
        rows["q"].append(robot.get_qpos().cpu().numpy().copy())
        rows["qd"].append(robot.get_qvel().cpu().numpy().copy())
        rows["readout"].append(robot.get_link_incoming_joint_forces().cpu().numpy()[:, 1:8].copy())
        force = robot.get_net_contact_forces(names)
        rows["contact"].append(torch.linalg.norm(force, dim=-1).sum(dim=-1).cpu().numpy().reshape(-1).copy())

    u._after_simulation_step = after_physics_step
    for k in range(int(seconds * CTRL_HZ)):
        action = np.zeros((num_envs, 8), dtype=np.float32)
        action[:, :7] = 0.4 * np.cos(2 * np.pi * k / 20 + np.arange(7))
        action[:, 7] = 1.0
        env.step(torch.from_numpy(action))
    env.close()

    q, qd, readout = (np.array(rows[k], dtype=float) for k in ("q", "qd", "readout"))   # (rows, envs, ...)
    free = np.flatnonzero(np.array(rows["contact"]).max(axis=0) <= CONTACT_N)
    out = {"backend": backend, "num_envs": num_envs, "physics_rows": int(q.shape[0]), "envs_without_contact": int(free.size)}
    if free.size == 0:
        return {**out, "pass": False, "error": "every arm touched something"}
    model = model_for_job(job)

    def rms(element, sign):
        per_env = [momentum_balance_rms(model, q[:, e], qd[:, e, :7], sign * readout[:, e, :, element], SIM_DT) for e in free]
        return np.median(per_env, axis=0)

    by_element = {f"{'+' if s > 0 else '-'}{i}": float(rms(i, s).max()) for i in range(6) for s in (1, -1)}
    best = min(by_element, key=by_element.get)
    expected = rms(TORQUE_ELEMENT, 1)
    return {**out,
            "momentum_balance_rms_nm": expected.round(4).tolist(),
            "pass": bool(expected.max() <= PASS_NM),
            "best_element": {"index": int(best[1]), "sign": 1 if best[0] == "+" else -1},
            "worst_joint_rms_by_element": {k: round(v, 3) for k, v in by_element.items()}}
