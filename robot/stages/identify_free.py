"""Stage IB: Stage ID's question with no contact model and no friction law. Given the true state, can single-stance walking give back
each leg joint's strength and dry friction, and a payload, when the stance foot's force is removed by algebra and friction is only
known to be some torque no larger than its size? Protocol in report/notes.md.

At every physics step with exactly one body on the floor and no joint at its limit, the nominal model's equation of motion is solved
with the true state, less the model's dry friction on the floating base: the base rows give that body's wrench, and the joint rows minus its share give each joint's missing torque
(missing = −λ command + f + Δm per_kg, |f| ≤ c). A linear program finds the λ, c and Δm with the smallest Σ c / quiet-walking torque.

    python -m robot.stages.identify_free --workers 16
"""

import argparse
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import HORIZON, build_episode, realistic_walker
from robot.paths import RESULTS
from robot.stages import identify as idf
from robot.walker import fallen

OUT, TRIALS = RESULTS / "identify-free.json", RESULTS / "identify-free-trials.json.gz"
BASE = {"h1": 8_100_000, "g1": 8_400_000}         # conditions +0, quiet walks +100,000 + 100 per condition
LIMIT_GAP = 0.01                                  # rad: samples with any leg joint this close to its range's end are left out
nominal: dict[str, Any] = {}


class Observer:
    """Before each physics step, in single stance with no joint at a limit: each leg joint's missing torque against the nominal model,
    its command, whether that command is below the torque limit, and the stance body's per-kg payload signature."""

    def __init__(self, walker: Any, robot: str) -> None:
        if nominal.get("robot") != robot:
            plain, heavy = realistic_walker(robot)[0].model, realistic_walker(robot)[0].model
            heavy.body_mass[heavy.body("pelvis").id] += 1.0
            joints = plain.actuator_trnid[: walker.legs, 0]
            nominal.update(robot=robot, plain=plain, heavy=heavy, dp=mujoco.MjData(plain), dh=mujoco.MjData(heavy),  # type: ignore[attr-defined]
                           limit=plain.jnt_actfrcrange[joints].copy(), range=plain.jnt_range[joints].copy())
        for m in (nominal["plain"], nominal["heavy"]):
            m.opt.gravity[:] = walker.model.opt.gravity     # the gravity sensor reads the slope
        self.true, self.rows = mujoco.MjData(walker.model), []  # type: ignore[attr-defined]

    def __call__(self, w: Any) -> None:
        t, n = self.true, w.legs
        t.qpos[:], t.qvel[:], t.ctrl[:] = w.data.qpos, w.data.qvel, w.data.ctrl
        mujoco.mj_forward(w.model, t)  # type: ignore[attr-defined]
        contacts = t.contact[: t.ncon]
        touching = {int(w.model.geom_bodyid[g]) for c in contacts for g in (c.geom1, c.geom2) if g != w.floor}
        q, edge = t.qpos[7 : 7 + n], nominal["range"]
        if len(touching) != 1 or any(w.floor not in (c.geom1, c.geom2) for c in contacts) or np.any((q < edge[:, 0] + LIMIT_GAP) | (q > edge[:, 1] - LIMIT_GAP)):
            return
        out = []
        for model, data in ((nominal["plain"], nominal["dp"]), (nominal["heavy"], nominal["dh"])):
            data.qpos[:], data.qvel[:] = t.qpos, t.qvel
            mujoco.mj_fwdPosition(model, data)  # type: ignore[attr-defined]
            mujoco.mj_fwdVelocity(model, data)  # type: ignore[attr-defined]
            full = np.zeros((model.nv, model.nv))
            mujoco.mj_fullM(model, full, data.qM)  # type: ignore[attr-defined]
            out.append(full @ t.qacc + data.qfrc_bias - data.qfrc_passive)
        command = np.clip(t.ctrl[:n], nominal["limit"][:, 0], nominal["limit"][:, 1])
        r = out[0].copy()
        r[6 : 6 + n] -= command
        for k in range(t.nefc):                           # the model gives the floating base dry friction too, which no real pelvis has
            if t.efc_type[k] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF and t.efc_id[k] < 6:  # type: ignore[attr-defined]
                r[t.efc_id[k]] -= t.efc_force[k]
        jacp, jacr = np.zeros((3, w.model.nv)), np.zeros((3, w.model.nv))
        mujoco.mj_jacBody(nominal["plain"], nominal["dp"], jacp, jacr, touching.pop())  # type: ignore[attr-defined]
        base, legs = np.r_[jacp, jacr][:, :6], np.r_[jacp, jacr][:, 6 : 6 + n]
        missing = r[6 : 6 + n] - legs.T @ np.linalg.solve(base.T, r[:6])
        per_kg = legs.T @ np.linalg.solve(base.T, (out[1] - out[0])[:6])
        self.rows.append(np.r_[missing, command, per_kg, command == t.ctrl[:n]])


def fitted(rows: np.ndarray, legs: int, torque: np.ndarray) -> dict[str, Any]:
    """The linear program: |missing + λ command − Δm per_kg| ≤ c for every joint and sample whose command is below the limit;
    minimise Σ c / torque. Variables λ (legs), c (legs), Δm."""
    missing, command, per_kg, free = (rows[:, k * legs : (k + 1) * legs] for k in range(4))
    t, j = np.nonzero(free)
    k, cols = np.arange(len(t)), 2 * legs + 1
    upper = coo_matrix((np.r_[command[t, j], -np.ones(len(t)), -per_kg[t, j]], (np.r_[k, k, k], np.r_[j, legs + j, np.full(len(t), 2 * legs)])), (len(t), cols))
    lower = coo_matrix((np.r_[-command[t, j], -np.ones(len(t)), per_kg[t, j]], (np.r_[k, k, k], np.r_[j, legs + j, np.full(len(t), 2 * legs)])), (len(t), cols))
    fit = linprog(np.r_[np.zeros(legs), 1 / torque, 0.0], A_ub=vstack([upper, lower]).tocsr(), b_ub=np.r_[-missing[t, j], missing[t, j]],
                  bounds=[(-0.5, 1.0)] * legs + [(0, None)] * legs + [(-5.0, 20.0)], method="highs")
    x = fit.x
    return {"lambda": np.round(x[:legs], 5).tolist(), "friction": np.round(x[legs : 2 * legs], 5).tolist(), "payload": round(float(x[-1]), 5)}


def identified(task: tuple[str, int, dict[str, Any], int]) -> dict[str, Any]:
    robot, c, condition, base = task
    walker, rows = st.damaged(robot, condition), []
    torque = np.array(read_json(st.ROOT / f"{robot}.json")["plan"]["torque"])
    for i in range(idf.WALKS):
        walker.observer = Observer(walker, robot)
        run = build_episode(walker, base + 100_000 + 100 * c + i, None, True)
        for _ in range(HORIZON):
            now = run.step(observe=False)
            if fallen(now["height"], now["tilt"], walker.fall_height):
                break
        rows += walker.observer.rows
    walker.observer = None
    if not rows:
        return {"condition": c, "samples": 0, "lambda": [None] * walker.legs, "friction": [None] * walker.legs, "payload": None}
    fit = fitted(np.array(rows), walker.legs, torque)
    return {"condition": c, "samples": len(rows)} | fit | {"friction": np.round(np.array(fit["friction"]) - st.worker["friction"], 5).tolist()}


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        torque = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
        conds = idf.conditions(torque, BASE[robot])
        rows = Checkpoint(st.ROOT / f"identify-free-{robot}.json", {"robot": robot, "base": BASE[robot], "conditions": conds, "walks": idf.WALKS}).collect_in(
            "rows", [(robot, c, cond, BASE[robot]) for c, cond in enumerate(conds)], identified, workers)
        trials[robot] = {"conditions": conds, "rows": rows, "torque": torque}
        result[robot] = idf.analysed(robot, conds, rows, torque)
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, {k: v for k, v in result[robot].items() if k != "by_joint"}, flush=True)
    write_json(OUT, result | {"verdicts": {k: all(r[k] for r in result.values()) for k in ("id1", "id2", "id3", "id4", "id5")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
