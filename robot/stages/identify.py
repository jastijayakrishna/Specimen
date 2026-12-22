"""Stage ID: can 32 s of quiet walking give back each leg joint's motor strength and friction, a pelvis payload and the floor's
friction, when the true simulator state is handed over? The upper bound for a physics-plus-digital-twin check. Protocol in report/notes.md.

Every tenth physics step, settling included, the true position, speed, command and acceleration are kept. A twin, the nominal model with
strength loss λ and added dry friction c per leg joint, a pelvis payload and a floor-friction scale, predicts the acceleration from the
same state and command with MuJoCo's own contact and friction solver; least squares, started from a healthy twin, fits all of them.

    python -m robot.stages.identify --workers 16
"""

import argparse
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import least_squares

from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import HORIZON, build_episode, realistic_walker
from robot.paths import RESULTS
from robot.walker import fallen

OUT, TRIALS = RESULTS / "identify.json", RESULTS / "identify-trials.json.gz"
BASE = {"h1": 7_500_000, "g1": 7_800_000}         # conditions +0, quiet walks +100,000 + 100 per condition
WALKS, EVERY, LAMBDA_TOL, FRICTION_TOL, MASS_TOL, FLOOR_TOL = 4, 10, 0.05, 0.10, 0.3, 0.05


def fault(rng: np.random.Generator, joint: int, kind: str, torque: list[float]) -> dict[str, Any]:
    level = float(rng.uniform(0.3, 1.0)) if kind == "strength" else float(rng.uniform(0, 2))
    return {"joint": joint, "kind": kind, "level": round(level, 4), "friction_nm": round(level * torque[joint], 4) if kind == "friction" else 0.0}


def conditions(torque: list[float], base: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng([base, 1])
    healthy = {"joint": None, "kind": "healthy", "level": 1.0}
    joint, kind = lambda: int(rng.integers(len(torque))), lambda: ("strength", "friction")[rng.integers(2)]
    out = [healthy] * 24
    for k in ("strength", "friction"):
        out += [{"joint": f["joint"], "kind": k, "faults": [f]} for f in (fault(rng, joint(), k, torque) for _ in range(48))]
    out += [healthy | {"kind": "payload", "benign": {"payload": round(float(rng.uniform(1, 3)), 4)}} for _ in range(24)]
    for _ in range(48):
        faults = [fault(rng, int(j), kind(), torque) for j in rng.choice(len(torque), 2, replace=False)]
        out.append({"joint": faults[0]["joint"], "kind": "double", "faults": faults})
    for _ in range(24):
        f = fault(rng, joint(), kind(), torque)
        out.append({"joint": f["joint"], "kind": "payload_fault", "faults": [f], "benign": {"payload": round(float(rng.uniform(1, 3)), 4)}})
    out += [healthy | {"kind": "floor", "benign": {"floor": round(float(rng.uniform(0.7, 1.3)), 4)}} for _ in range(12)]
    out += [healthy | {"kind": "slope", "benign": {"slope": round(float(rng.uniform(1, 3)), 4), "direction": round(float(rng.uniform(0, 2 * np.pi)), 4)}} for _ in range(12)]
    return out


def recorded(robot: str, c: int, condition: dict[str, Any], base: int) -> tuple[Any, list[tuple[np.ndarray, ...]]]:
    walker, kept = st.damaged(robot, condition), []
    true = mujoco.MjData(walker.model)  # type: ignore[attr-defined]
    steps = 0

    def keep(w: Any) -> None:
        nonlocal steps
        steps += 1
        if steps % EVERY == 0:
            true.qpos[:], true.qvel[:], true.ctrl[:] = w.data.qpos, w.data.qvel, w.data.ctrl
            mujoco.mj_forward(w.model, true)  # type: ignore[attr-defined]
            kept.append((true.qpos.copy(), true.qvel.copy(), true.ctrl.copy(), true.qacc.copy()))

    walker.observer = keep
    for i in range(WALKS):
        steps = 0
        run = build_episode(walker, base + 100_000 + 100 * c + i, None, True)
        for _ in range(HORIZON):
            now = run.step(observe=False)
            if fallen(now["height"], now["tilt"], walker.fall_height):
                break
    walker.observer = None
    return walker, kept


def identified(task: tuple[str, int, dict[str, Any], int]) -> dict[str, Any]:
    """The fit, its residual in N m (each sample's acceleration error weighted by the twin's mass matrix) and the number of samples."""
    robot, c, condition, base = task
    walker, kept = recorded(robot, c, condition, base)
    twin, _ = realistic_walker(robot)
    m, n = twin.model, twin.legs
    m.opt.gravity[:] = walker.model.opt.gravity          # the gravity sensor reads the slope
    dofs, pelvis = m.jnt_dofadr[m.actuator_trnid[:n, 0]], m.body("pelvis").id
    friction, mass, mu, d = m.dof_frictionloss[dofs].copy(), float(m.body_mass[pelvis]), twin.friction, mujoco.MjData(m)  # type: ignore[attr-defined]
    weights = []
    for qpos, *_ in kept:
        d.qpos[:] = qpos
        mujoco.mj_fwdPosition(m, d)  # type: ignore[attr-defined]
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, full, d.qM)  # type: ignore[attr-defined]
        weights.append(np.linalg.cholesky(full).T)

    def residual(x: np.ndarray) -> np.ndarray:
        m.actuator_gainprm[:n, 0], m.dof_frictionloss[dofs] = 1 - x[:n], friction + x[n : 2 * n]
        m.body_mass[pelvis], m.geom_friction[twin.floor, 0] = mass + x[2 * n], mu * x[-1]
        out = []
        for (qpos, qvel, ctrl, qacc), w in zip(kept, weights, strict=True):
            d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:] = qpos, qvel, ctrl, qacc
            mujoco.mj_forward(m, d)  # type: ignore[attr-defined]
            out.append(w @ (d.qacc - qacc))
        return np.concatenate(out)

    lo, hi = np.r_[np.full(n, -0.5), np.zeros(n), -5.0, 0.2], np.r_[np.ones(n), np.full(n, 200.0), 20.0, 3.0]
    fit = least_squares(residual, np.r_[np.zeros(2 * n + 1), 1.0], bounds=(lo, hi), x_scale=np.r_[np.full(n, 0.1), np.ones(n + 1), 0.1], diff_step=1e-4, max_nfev=100)
    x = fit.x
    return {"condition": c, "samples": len(kept), "residual_nm": round(float(np.sqrt(np.mean(fit.fun**2))), 8),
            "lambda": np.round(x[:n], 5).tolist(), "friction": np.round(x[n : 2 * n], 5).tolist(), "payload": round(float(x[2 * n]), 5), "floor": round(float(x[-1]), 5)}


def analysed(robot: str, conds: list[dict[str, Any]], rows: list[dict[str, Any]], torque: list[float], strict: bool = False) -> dict[str, Any]:
    """strict: a single fault counts as found only if its joint's other value is also right."""
    n = len(torque)
    lam_err, fri_err, mass_err, kinds = np.zeros((len(conds), n)), np.zeros((len(conds), n)), np.zeros(len(conds)), [c["kind"] for c in conds]
    faulted = np.zeros((len(conds), n), bool)
    for k, (cond, row) in enumerate(zip(conds, rows, strict=True)):
        lam, fri = np.zeros(n), np.zeros(n)
        for f in cond.get("faults", []):
            faulted[k, f["joint"]] = True
            if f["kind"] == "strength":
                lam[f["joint"]] = 1 - f["level"]
            else:
                fri[f["joint"]] = f["friction_nm"]
        lam_err[k] = np.abs(np.array(row["lambda"], float) - lam)
        fri_err[k] = np.abs(np.array(row["friction"], float) - fri) / np.array(torque)      # as shares of the joint's quiet-walking torque
        mass_err[k] = abs(np.float64(row["payload"] if row["payload"] is not None else np.nan) - cond.get("benign", {}).get("payload", 0.0))
    lam_err, fri_err, mass_err = (np.nan_to_num(e, nan=np.inf) for e in (lam_err, fri_err, mass_err))     # no fit: a miss
    ok = (lam_err <= LAMBDA_TOL) & (fri_err <= FRICTION_TOL)
    single = {k: [i for i, x in enumerate(kinds) if x == k] for k in ("strength", "friction")}

    def share(x: Any) -> float:
        return round(float(np.mean(x)), 4)

    def hit(ids: list[int], err: np.ndarray, tol: float) -> list[bool]:
        return [bool(err[i, conds[i]["joint"]] <= tol and (ok[i, conds[i]["joint"]] or not strict)) for i in ids]

    doubles = [i for i, x in enumerate(kinds) if x == "double"]
    with_mass = [i for i, x in enumerate(kinds) if x in ("payload", "payload_fault")]
    without_mass = [i for i, x in enumerate(kinds) if x not in ("payload", "payload_fault")]
    names = read_json(st.OUT)[robot]["joints"]
    out: dict[str, Any] = {"samples": share([r["samples"] for r in rows])}
    if "residual_nm" in rows[0]:
        out["residual_nm_max"] = max(r["residual_nm"] for r in rows)
    if "floor" in rows[0]:
        out["floor_found"] = share([abs(row["floor"] - cond.get("benign", {}).get("floor", 1.0)) <= FLOOR_TOL for cond, row in zip(conds, rows, strict=True)])
    out |= {
           "strength_found": share(hit(single["strength"], lam_err, LAMBDA_TOL)), "friction_found": share(hit(single["friction"], fri_err, FRICTION_TOL)),
           "clean_joints": share(ok[~faulted]),
           "faulted_right": share(ok[faulted]),
           "doubles_found": share([all(ok[i, f["joint"]] for f in conds[i]["faults"]) for i in doubles]),
           "payload_found": share(mass_err[with_mass] <= MASS_TOL), "no_false_payload": share(mass_err[without_mass] <= MASS_TOL),
           "payload_fault_found": share([bool(ok[i, conds[i]["joint"]]) for i, x in enumerate(kinds) if x == "payload_fault"]),
           "by_kind_clean": {k: share(ok[[i for i, x in enumerate(kinds) if x == k]][~faulted[[i for i, x in enumerate(kinds) if x == k]]]) for k in ("healthy", "payload", "floor", "slope")},
           "by_joint": {name: {"lambda_median": round(float(np.median(lam_err[:, j])), 4), "lambda_p90": round(float(np.quantile(lam_err[:, j], 0.9)), 4),
                               "friction_median": round(float(np.median(fri_err[:, j])), 4), "friction_p90": round(float(np.quantile(fri_err[:, j], 0.9)), 4),
                               "strength_found": share(hit([i for i in single["strength"] if conds[i]["joint"] == j], lam_err, LAMBDA_TOL)) if any(conds[i]["joint"] == j for i in single["strength"]) else None,
                               "friction_found": share(hit([i for i in single["friction"] if conds[i]["joint"] == j], fri_err, FRICTION_TOL)) if any(conds[i]["joint"] == j for i in single["friction"]) else None}
                        for j, name in enumerate(names)},
           "friction_found_by_size": {f"{lo}-{hi}": share([fri_err[i, conds[i]["joint"]] <= FRICTION_TOL for i in single["friction"] if lo <= conds[i]["faults"][0]["level"] < hi])
                                      for lo, hi in ((0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2))},
           "payload_median_error_kg": round(float(np.median(mass_err[with_mass])), 4)}
    return out | {"id1": out["strength_found"] >= 0.9, "id2": out["friction_found"] >= 0.9, "id3": out["clean_joints"] >= 0.95,
                  "id4": out["doubles_found"] >= 0.9, "id5": out["payload_found"] >= 0.9 and out["no_false_payload"] >= 0.95}


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        torque = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
        conds = conditions(torque, BASE[robot])
        rows = Checkpoint(st.ROOT / f"identify-{robot}.json", {"robot": robot, "base": BASE[robot], "conditions": conds, "walks": WALKS, "every": EVERY}).collect_in(
            "rows", [(robot, c, cond, BASE[robot]) for c, cond in enumerate(conds)], identified, workers)
        trials[robot] = {"conditions": conds, "rows": rows, "torque": torque}
        result[robot] = analysed(robot, conds, rows, torque)
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, {k: v for k, v in result[robot].items() if k != "by_joint"}, flush=True)
    write_json(OUT, result | {"verdicts": {k: all(r[k] for r in result.values()) for k in ("id1", "id2", "id3", "id4", "id5")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
