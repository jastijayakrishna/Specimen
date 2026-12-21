"""Stage SN: Stage IB's identification from what a robot can sense. Each walk is recorded once; the sensing is then made worse one
piece at a time, at realistic and at worst-case noise, for quiet walks and for walks under a probe of changing commands.
Protocol in report/notes.md.

    true      the simulator's state, as in Stage IB
    blur      the same exact equation, every term then smoothed by the Gaussian the noisy levels need: smoothing's own cost
    angles    + joint angles with noise; speed and acceleration from a smoothing filter over them
    imu       + the pelvis from a noisy gyro and accelerometer, a tilt error, and speed from the stance leg
    contact   + single stance read from the feet's heights instead of the true contacts

    python -m robot.identify_sensed --workers 16
"""

import argparse
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, eye, hstack, vstack

from robot import identify as idf
from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import HORIZON, build_episode, realistic_walker
from robot.identify_free import LIMIT_GAP
from robot.paths import RESULTS
from robot.walker import CTRL_HZ, DECIMATION, fallen

OUT, TRIALS = RESULTS / "identify-sensed.json", RESULTS / "identify-sensed-trials.json.gz"
BASE = {"h1": 8_700_000, "g1": 9_000_000}         # conditions +0, quiet walks +100,000 + 100 per condition, probed walks +50 more
EVERY, SIGMA, GAP, SLACK = 5, 10, 0.02, 0.02     # fit every 5th step; smoothing width (steps); stance foot this much lower (m); share outside c
NOISE = {"real": {"angle": 0.001, "gyro": 0.02, "accel": 0.05, "tilt": 0.01}, "worst": {"angle": 0.01, "gyro": 0.2, "accel": 0.5, "tilt": 0.05}}
LEVELS = ("true", "blur", "angles", "imu", "contact")
PROBE = [(1, 0, 0), (0, 0, 0), (0, 0.3, 0), (0, -0.3, 0), (0.5, 0, 0.5), (0.5, 0, -0.5), (0, 0, 0.5), (0, 0, -0.5), (1, 0, 0)]  # 1 s each after 1 s
nominal: dict[str, Any] = {}


def walked(walker: Any, seed: int, probe: bool) -> dict[str, np.ndarray]:
    """One walk at the physics rate: true position, speed, acceleration and command, the touching body when it is the only contact
    (else −1), and the model's dry-friction force on the floating base."""
    true, log = mujoco.MjData(walker.model), []  # type: ignore[attr-defined]

    def keep(w: Any) -> None:
        true.qpos[:], true.qvel[:], true.ctrl[:] = w.data.qpos, w.data.qvel, w.data.ctrl
        mujoco.mj_forward(w.model, true)  # type: ignore[attr-defined]
        contacts = true.contact[: true.ncon]
        touching = {int(w.model.geom_bodyid[g]) for c in contacts for g in (c.geom1, c.geom2) if g != w.floor}
        alone = len(touching) == 1 and all(w.floor in (c.geom1, c.geom2) for c in contacts)
        base = np.zeros(6)
        for k in range(true.nefc):
            if true.efc_type[k] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF and true.efc_id[k] < 6:  # type: ignore[attr-defined]
                base[true.efc_id[k]] = true.efc_force[k]
        log.append((true.qpos.copy(), true.qvel.copy(), true.qacc.copy(), true.ctrl.copy(), touching.pop() if alone else -1, base))

    walker.observer = keep
    run = build_episode(walker, seed, None, True)
    for i in range(HORIZON):
        if probe and i >= CTRL_HZ:
            walker.cmd = np.array(PROBE[i // CTRL_HZ - 1], dtype=np.float32)
        now = run.step(observe=False)
        if fallen(now["height"], now["tilt"], walker.fall_height):
            break
    walker.observer = None
    return {k: np.array([x[i] for x in log]) for i, k in enumerate(("qpos", "qvel", "qacc", "ctrl", "body", "base"))}


def tilted(quat: np.ndarray, roll: float, pitch: float) -> np.ndarray:
    out, bias = np.zeros(4), np.zeros(4)
    mujoco.mju_euler2Quat(bias, np.array([roll, pitch, 0.0]), "xyz")  # type: ignore[attr-defined]
    mujoco.mju_mulQuat(out, quat, bias)  # type: ignore[attr-defined]
    return out


def sensed(rec: dict[str, np.ndarray], level: str, noise: dict[str, float], rng: np.random.Generator, n: int, feet: list[int]) -> dict[str, np.ndarray]:
    """What the fit is given at this level: position, speed and acceleration per step (base linear speed NaN where the stance leg
    must supply it), the touching body per step (−1 where none is used), and the command, below-limit mask and base friction.
    Past the true level every signal, the command included, passes once through the same Gaussian, so the equation stays balanced."""
    qpos, qvel, qacc, body = rec["qpos"].copy(), rec["qvel"].copy(), rec["qacc"].copy(), rec["body"].copy()
    limit = nominal["limit"]
    command = np.clip(rec["ctrl"][:, :n], limit[:, 0], limit[:, 1])
    free, steps = command == rec["ctrl"][:, :n], len(qpos)
    if level == "true":
        return {"qpos": qpos, "qvel": qvel, "qacc": qacc, "body": body, "command": command, "free": free, "base": rec["base"]}
    dt, reach = nominal["plain"].opt.timestep, 3 * SIGMA

    def smooth(x: np.ndarray, order: int = 0) -> np.ndarray:
        return gaussian_filter1d(x, SIGMA, axis=0, order=order, mode="nearest") / dt**order

    angles = qpos[:, 7:] + rng.uniform(-1, 1, (steps, n)) * noise["angle"]
    qpos[:, 7:], qvel[:, 6:], qacc[:, 6:] = (smooth(angles, d) for d in range(3))
    qvel[:, :6], qacc[:, :6] = smooth(rec["qvel"][:, :6]), smooth(rec["qacc"][:, :6])
    if level in ("imu", "contact"):
        roll, pitch = rng.uniform(-1, 1, 2) * noise["tilt"]                 # the orientation estimate's error, fixed over the walk
        qpos[:, 3:7] = [tilted(q, roll, pitch) for q in qpos[:, 3:7]]
        gyro = rec["qvel"][:, 3:6] + rng.uniform(-1, 1, (steps, 3)) * noise["gyro"]
        qvel[:, 3:6], qacc[:, 3:6] = smooth(gyro), smooth(gyro, 1)
        gravity = nominal["plain"].opt.gravity
        accel = np.einsum("tji,tj->ti", np.array([q2m(q) for q in rec["qpos"][:, 3:7]]), rec["qacc"][:, :3] - gravity)
        accel = smooth(accel + rng.uniform(-1, 1, (steps, 3)) * noise["accel"])
        qacc[:, :3] = np.einsum("tij,tj->ti", np.array([q2m(q) for q in qpos[:, 3:7]]), accel) + gravity
        qvel[:, :3] = np.nan
    if level == "contact":
        m, d, body = nominal["plain"], nominal["dp"], np.full(steps, -1)
        for t in range(steps):
            d.qpos[:] = qpos[t]
            mujoco.mj_kinematics(m, d)  # type: ignore[attr-defined]
            low, high = sorted(feet, key=lambda f: d.xpos[f][2])
            if d.xpos[high][2] - d.xpos[low][2] > GAP:
                body[t] = low
    steady = [reach <= t < steps - reach and body[t] >= 0 and np.all(body[t - reach : t + reach + 1] == body[t]) for t in range(steps)]
    free = np.array([free[max(0, t - reach) : t + reach + 1].all(0) for t in range(steps)])
    return {"qpos": qpos, "qvel": qvel, "qacc": qacc, "body": np.where(np.array(steady), body, -1), "command": smooth(command), "free": free, "base": smooth(rec["base"])}


def q2m(quat: np.ndarray) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, quat)  # type: ignore[attr-defined]
    return out.reshape(3, 3)


def rows_of(state: dict[str, np.ndarray], n: int, every: int = EVERY) -> list[tuple[int, np.ndarray]]:
    """Stage IB's missing torques, command, per-kg signature and below-limit mask, every `every`-th usable step, with its step."""
    out, edge = [], nominal["range"]
    for t in range(0, len(state["qpos"]), every):
        b, q = int(state["body"][t]), state["qpos"][t]
        if b < 0 or np.any((q[7:] < edge[:, 0] + LIMIT_GAP) | (q[7:] > edge[:, 1] - LIMIT_GAP)):
            continue
        qvel, r = state["qvel"][t].copy(), []
        for model, data in ((nominal["plain"], nominal["dp"]), (nominal["heavy"], nominal["dh"])):
            data.qpos[:] = q
            if np.isnan(qvel[0]):                       # the stance body stands still: the pelvis's linear speed follows from the leg
                data.qvel[:] = 0
                mujoco.mj_kinematics(model, data)  # type: ignore[attr-defined]
                mujoco.mj_comPos(model, data)  # type: ignore[attr-defined]
                jacp = np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, data, jacp, None, b)  # type: ignore[attr-defined]
                qvel[:3] = -jacp[:, 3:] @ qvel[3:]
            data.qvel[:] = qvel
            mujoco.mj_fwdPosition(model, data)  # type: ignore[attr-defined]
            mujoco.mj_fwdVelocity(model, data)  # type: ignore[attr-defined]
            full = np.zeros((model.nv, model.nv))
            mujoco.mj_fullM(model, full, data.qM)  # type: ignore[attr-defined]
            r.append(full @ state["qacc"][t] + data.qfrc_bias - data.qfrc_passive)
        command = state["command"][t]
        plain = r[0].copy()
        plain[6 : 6 + n] -= command
        plain[:6] -= state["base"][t]                   # the model's dry friction on the floating base, which no real pelvis has
        jacp, jacr = np.zeros((3, nominal["plain"].nv)), np.zeros((3, nominal["plain"].nv))
        mujoco.mj_jacBody(nominal["plain"], nominal["dp"], jacp, jacr, b)  # type: ignore[attr-defined]
        jac = np.r_[jacp, jacr]
        base, legs = jac[:, :6], jac[:, 6 : 6 + n]
        out.append((t, np.r_[plain[6 : 6 + n] - legs.T @ np.linalg.solve(base.T, plain[:6]), command,
                         legs.T @ np.linalg.solve(base.T, (r[1] - r[0])[:6]), state["free"][t]]))
    return out


def blurred(state: dict[str, np.ndarray], n: int) -> list[tuple[int, np.ndarray]]:
    """The exact rows at every step, smoothed along each stretch on one stance body; kept every EVERY-th step at least 3 sigma inside."""
    rows, kept, reach = rows_of(state, n, 1), [], 3 * SIGMA
    if not rows:
        return []
    steps, values = np.array([t for t, _ in rows]), np.array([r for _, r in rows])
    cuts = np.nonzero((np.diff(steps) != 1) | (np.diff(state["body"][steps]) != 0))[0] + 1
    for part in np.split(np.arange(len(steps)), cuts):
        if len(part) <= 2 * reach:
            continue
        smooth = gaussian_filter1d(values[part, : 3 * n], SIGMA, axis=0, mode="nearest")
        kept += [(steps[part[i]], np.r_[smooth[i], values[part[i - reach : i + reach + 1], 3 * n :].min(0)]) for i in range(reach, len(part) - reach, EVERY)]
    return kept


def fitted(rows: np.ndarray, legs: int, torque: np.ndarray) -> dict[str, Any]:
    """Stage IB's linear program with slack: |missing + λ command − Δm per_kg| ≤ c + s, s ≥ 0, minimising Σ (c + Σ s / (SLACK × N)) /
    torque, so about SLACK of each joint's samples may lie outside c."""
    missing, command, per_kg, free = (rows[:, k * legs : (k + 1) * legs] for k in range(4))
    t, j = np.nonzero(free.astype(bool))
    k, cols = np.arange(len(t)), 2 * legs + 1
    upper = coo_matrix((np.r_[command[t, j], -np.ones(len(t)), -per_kg[t, j]], (np.r_[k, k, k], np.r_[j, legs + j, np.full(len(t), 2 * legs)])), (len(t), cols))
    lower = coo_matrix((np.r_[-command[t, j], -np.ones(len(t)), per_kg[t, j]], (np.r_[k, k, k], np.r_[j, legs + j, np.full(len(t), 2 * legs)])), (len(t), cols))
    slack = -eye(len(t))
    counts = np.bincount(j, minlength=legs)
    cost = np.r_[np.zeros(legs), 1 / torque, 0.0, 1 / (SLACK * counts[j] * torque[j])]
    fit = linprog(cost, A_ub=vstack([hstack([upper, slack]), hstack([lower, slack])]).tocsr(), b_ub=np.r_[-missing[t, j], missing[t, j]],
                  bounds=[(-0.5, 1.0)] * legs + [(0, None)] * legs + [(-5.0, 20.0)] + [(0, None)] * len(t), method="highs")
    x = fit.x
    return {"lambda": np.round(x[:legs], 5).tolist(), "friction": np.round(x[legs : 2 * legs] - st.worker["friction"], 5).tolist(), "payload": round(float(x[2 * legs]), 5)}


def configs() -> list[tuple[str, str, bool]]:
    return [(level, noise, probe) for probe in (False, True) for level in LEVELS for noise in (("none",) if level in ("true", "blur") else ("real", "worst"))]


def name(level: str, noise: str, probe: bool) -> str:
    return f"{'probe' if probe else 'quiet'}-{level}-{noise}"


def identified(task: tuple[str, int, dict[str, Any], int]) -> dict[str, Any]:
    robot, c, condition, base = task
    walker = st.damaged(robot, condition)
    n = walker.legs
    if nominal.get("robot") != robot:
        plain, heavy = realistic_walker(robot)[0].model, realistic_walker(robot)[0].model
        heavy.body_mass[heavy.body("pelvis").id] += 1.0
        joints = plain.actuator_trnid[:n, 0]
        nominal.update(robot=robot, plain=plain, heavy=heavy, dp=mujoco.MjData(plain), dh=mujoco.MjData(heavy),  # type: ignore[attr-defined]
                       limit=plain.jnt_actfrcrange[joints].copy(), range=plain.jnt_range[joints].copy())
    for m in (nominal["plain"], nominal["heavy"]):
        m.opt.gravity[:] = walker.model.opt.gravity     # the gravity sensor reads the slope
    torque = np.array(read_json(st.ROOT / f"{robot}.json")["plan"]["torque"])
    records = {probe: [walked(walker, base + 100_000 + 100 * c + 50 * probe + i, probe) for i in range(idf.WALKS)] for probe in (False, True)}
    out = {"condition": c, "fell": {str(p): sum(len(r["qpos"]) < HORIZON * DECIMATION for r in recs) for p, recs in records.items()}}
    for level, noise, probe in configs():
        rng = np.random.default_rng([base, c, LEVELS.index(level), int(noise == "worst"), int(probe)])
        states = [sensed(rec, "true" if level == "blur" else level, NOISE.get(noise, {}), rng, n, walker.feet) for rec in records[probe]]
        rows = [row for state in states for _, row in (blurred(state, n) if level == "blur" else rows_of(state, n))]
        fit = fitted(np.array(rows), n, torque) if rows else {"lambda": [None] * n, "friction": [None] * n, "payload": None}
        out[name(level, noise, probe)] = {"condition": c, "samples": len(rows)} | fit
    return out


def finite(x: Any) -> Any:
    """The summary with every non-finite number (an empty share, or a median over missing fits) written as null."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    return None if isinstance(x, float) and not np.isfinite(x) else x


def summarised(robot: str, t: dict[str, Any]) -> dict[str, Any]:
    conds, rows, torque = t["conditions"], t["rows"], t["torque"]
    out = {"fell": {p: sum(r["fell"][p] for r in rows) for p in ("False", "True")},
           "no_samples": {name(*cfg): sum(r[name(*cfg)]["payload"] is None for r in rows) for cfg in configs()}}
    for config in configs():
        out[name(*config)] = finite(idf.analysed(robot, conds, [r[name(*config)] for r in rows], torque, strict=True))
    return out


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        torque = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
        conds = idf.conditions(torque, BASE[robot])
        rows = Checkpoint(st.ROOT / f"identify-sensed-{robot}.json", {"robot": robot, "base": BASE[robot], "conditions": conds, "walks": idf.WALKS}).collect_in(
            "rows", [(robot, c, cond, BASE[robot]) for c, cond in enumerate(conds)], identified, workers)
        trials[robot] = {"conditions": conds, "rows": rows, "torque": torque}
        result[robot] = summarised(robot, trials[robot])
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        for k, v in result[robot].items():
            print(robot, k, v if k in ("fell", "no_samples") else {m: v[m] for m in ("samples", "strength_found", "friction_found", "clean_joints", "doubles_found", "payload_found", "no_false_payload", "faulted_right")}, flush=True)
    quiet, probe = name("contact", "real", False), name("contact", "real", True)
    verdicts = {f"sn{i + 1}": all(r[quiet][k] for r in result.values()) for i, k in enumerate(("id1", "id2", "id3", "id4", "id5"))}
    write_json(OUT, result | {"verdicts": verdicts | {"sn6": all(r[probe]["faulted_right"] >= r[quiet]["faulted_right"] + 0.05 for r in result.values())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
