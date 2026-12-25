"""What a walking robot's own sensors say about its joints: the torque each joint's motion needed, beside the torque it was asked for.

Joint angles and speeds, a gyro, an accelerometer and an orientation estimate, all noisy, go through one Gaussian. While one foot stands, the
contact force follows from the pelvis's own balance, so the maker's model gives every joint's torque with no force sensor.
"""

from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from robot.core import HORIZON, realistic_walker
from robot.walker import DECIMATION

SIGMA, EVERY = 5, 5                         # smoothing width; every so many-th step is used (physics steps)
GAP, APART, LIMIT_GAP = 0.02, 0.01, 0.01    # one sole this much higher than the other (m); feet at least this far apart (m); joints this far from their stops (rad)
NOISE = {"angle": 0.001, "speed": 0.02, "gyro": 0.02, "accel": 0.05, "tilt": 0.01}      # uniform, ±: rad, rad/s, rad/s, m/s², rad
nominal: dict[str, Any] = {}                # the maker's model of the robot this process reads


def prepared(robot: str, walker: Any) -> None:
    """The maker's model of `robot`, which knows nothing of the unit it is used on."""
    if nominal.get("robot") != robot:
        m = realistic_walker(robot)[0].model
        joints = m.actuator_trnid[: walker.legs, 0]
        soles = {f: [g for g in range(m.ngeom) if m.geom_bodyid[g] == f and (m.geom_contype[g] or m.geom_conaffinity[g])] for f in walker.feet}
        nominal.update(robot=robot, model=m, data=mujoco.MjData(m), soles=soles, floor=walker.floor,  # type: ignore[attr-defined]
                       limit=m.jnt_actfrcrange[joints].copy(), range=m.jnt_range[joints].copy())


def tilted(quat: np.ndarray, roll: float, pitch: float) -> np.ndarray:
    out, bias = np.zeros(4), np.zeros(4)
    mujoco.mju_euler2Quat(bias, np.array([roll, pitch, 0.0]), "xyz")  # type: ignore[attr-defined]
    mujoco.mju_mulQuat(out, quat, bias)  # type: ignore[attr-defined]
    return out


def rotation(quat: np.ndarray) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, quat)  # type: ignore[attr-defined]
    return out.reshape(3, 3)


def sensed(rec: dict[str, np.ndarray], rng: np.random.Generator, n: int, feet: list[int], speed: float = NOISE["speed"]) -> dict[str, np.ndarray]:
    """What the reader is given: every signal noisy and smoothed once by the same Gaussian, the command included; the pelvis's linear speed
    left at zero, which Galilean invariance allows (checked to 1e-14); the stance body, −1 where none is used."""
    m, d, edge, soles, floor, limit = (nominal[k] for k in ("model", "data", "range", "soles", "floor", "limit"))
    dt, steps, reach = m.opt.timestep, len(rec["qpos"]), 3 * SIGMA

    def smooth(x: np.ndarray) -> np.ndarray:
        return gaussian_filter1d(x, SIGMA, axis=0, mode="nearest")

    def noisy(x: np.ndarray, size: float) -> np.ndarray:
        return x + rng.uniform(-1, 1, x.shape) * size

    command = np.clip(rec["ctrl"][:, :n], limit[:, 0], limit[:, 1])
    qpos, qvel, qacc = rec["qpos"].copy(), np.zeros_like(rec["qvel"]), np.zeros_like(rec["qacc"])
    qpos[:, 7:] = smooth(noisy(rec["qpos"][:, 7:], NOISE["angle"]))
    qvel[:, 6:] = smooth(noisy(rec["qvel"][:, 6:], speed))
    roll, pitch = rng.uniform(-1, 1, 2) * NOISE["tilt"]                 # the orientation estimate's error, fixed over the walk
    qpos[:, 3:7] = [tilted(q, roll, pitch) for q in qpos[:, 3:7]]
    qvel[:, 3:6] = smooth(noisy(rec["qvel"][:, 3:6], NOISE["gyro"]))
    qacc[:, 3:] = np.r_[np.diff(qvel[:, 3:], axis=0), np.zeros((1, m.nv - 3))] / dt
    gravity = m.opt.gravity
    accel = np.einsum("tji,tj->ti", np.array([rotation(q) for q in rec["qpos"][:, 3:7]]), rec["qacc"][:, :3] - gravity)
    qacc[:, :3] = np.einsum("tij,tj->ti", np.array([rotation(q) for q in qpos[:, 3:7]]), smooth(noisy(accel, NOISE["accel"]))) + gravity
    body = np.full(steps, -1)
    for t in range(steps):
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(m, d)  # type: ignore[attr-defined]
        (low, foot), (high, _) = sorted((min(mujoco.mj_geomDistance(m, d, g, floor, 1.0, None) for g in soles[f]), f) for f in feet)  # type: ignore[attr-defined]
        apart = min(mujoco.mj_geomDistance(m, d, a, b, 1.0, None) for a in soles[feet[0]] for b in soles[feet[1]])  # type: ignore[attr-defined]
        if high - low > GAP and apart > APART:
            body[t] = foot
    body[np.any((qpos[:, 7:] < edge[:, 0] + LIMIT_GAP) | (qpos[:, 7:] > edge[:, 1] - LIMIT_GAP), axis=1)] = -1
    if steps < HORIZON * DECIMATION:                                    # it fell: the last second is not walking
        body[-int(1 / dt):] = -1
    steady = [reach <= t < steps - reach and body[t] >= 0 and np.all(body[t - reach : t + reach + 1] == body[t]) for t in range(steps)]
    free = command == rec["ctrl"][:, :n]
    free = np.array([free[max(0, t - reach) : t + reach + 1].all(0) for t in range(steps)])
    return {"qpos": qpos, "qvel": qvel, "qacc": qacc, "body": np.where(np.array(steady), body, -1), "command": smooth(command), "free": free}


def rows_of(state: dict[str, np.ndarray], n: int, points: Any = ()) -> list[tuple[int, np.ndarray]]:
    """Every EVERY-th usable step, with each joint's missing torque (needed less asked), its command, and whether its motor was below its limit;
    then, for each of `points` on the trunk, the torque that one more kg there would have asked of each joint."""
    out, (m, d) = [], (nominal["model"], nominal["data"])
    for t in range(0, len(state["qpos"]), EVERY):
        b = int(state["body"][t])
        if b < 0:
            continue
        d.qpos[:], d.qvel[:] = state["qpos"][t], state["qvel"][t]
        mujoco.mj_fwdPosition(m, d)  # type: ignore[attr-defined]
        mujoco.mj_fwdVelocity(m, d)  # type: ignore[attr-defined]
        inertia, jacp, jacr = np.zeros((m.nv, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_fullM(m, inertia, d.qM)  # type: ignore[attr-defined]
        missing, command = inertia @ state["qacc"][t] + d.qfrc_bias - d.qfrc_passive, state["command"][t]
        missing[6 : 6 + n] -= command
        mujoco.mj_jacBody(m, d, jacp, jacr, b)  # type: ignore[attr-defined]
        jac = np.r_[jacp, jacr]                                          # the pelvis has no motor, so the ground must supply all that it misses
        turn, loads = rotation(state["qpos"][t, 3:7]), []
        for point in points:
            arm, spin, at = turn @ point, turn @ state["qvel"][t, 3:6], np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, at, None, d.xpos[1] + arm, 1)  # type: ignore[attr-defined]
            pull = at[:, :6].T @ (at[:, :6] @ state["qacc"][t, :6] + np.cross(spin, np.cross(spin, arm)) - m.opt.gravity)
            loads.append(-jac[:, 6 : 6 + n].T @ np.linalg.solve(jac[:, :6].T, pull))
        out.append((t, np.r_[missing[6 : 6 + n] - jac[:, 6 : 6 + n].T @ np.linalg.solve(jac[:, :6].T, missing[:6]), command, state["free"][t], *loads]))
    return out
