"""Stage ST: can a robot tell, from its own quiet walking alone, how much more often it would now fall to a push? Protocol in report/notes.md.

Each condition hides one change in one leg joint (weaker motor or added friction), drawn at random, or none. Its danger is how many more
of the same pushes the frozen walker falls to than when healthy; its quiet walks give per-second readings the robot has: how far the
velocity its legs feel is from the command, and each joint's gap between target and measured angle. A model that has never seen a
fault in a joint of that kind predicts the danger from a window of quiet walking.

    python -m robot.stethoscope --workers 16
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import mujoco
import numpy as np
from scipy.stats import binomtest, spearmanr

from robot.checkpoint import Checkpoint, read_json, start_worker, write_json
from robot.core import HORIZON, build_episode, realistic_walker
from robot.paths import DATA, RESULTS
from robot.stats import at_least, compare, flag_rule
from robot.walker import CTRL_HZ, fallen

ROOT, OUT = DATA / "stethoscope", RESULTS / "stethoscope.json"
SEED = {"h1": 2_200_000, "g1": 2_500_000}         # conditions +0, pushes +10,000, quiet walks +100,000 + 100 per condition, reference +50,000
CONDITIONS, HEALTHY, PUSHES, WALKS, REFERENCE = 240, 24, 160, 24, 200
STRENGTH = 1.25                                   # Stage DV's screened push strength on both robots
SETTLE = 2                                        # seconds of each walk left out: the robot is still settling
WINDOWS = (2, 4, 8, 16, 32, 64, 128, 192)         # seconds of quiet walking the robot reads
DANGER = 0.10                                     # a condition is dangerous if it raises push falls by at least 10 points (p < 0.05)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)

worker: dict[str, Any] = {}


def joint_type(name: str) -> str:
    return name.removeprefix("left_").removeprefix("right_")


def conditions(robot: str, torque: list[float], base: int | None = None) -> list[dict[str, Any]]:
    """HEALTHY unchanged conditions, then one change each in a random leg joint: motor strength 0.3-1, or Coulomb friction 0-2 times
    that joint's mean quiet-walking torque (N m). base: the first seed (Stage ST's by default)."""
    rng = np.random.default_rng([SEED[robot] if base is None else base, 1])
    out = [{"joint": None, "kind": "healthy", "level": 1.0}] * HEALTHY
    for _ in range(CONDITIONS - HEALTHY):
        joint, kind = int(rng.integers(len(torque))), ("strength", "friction")[rng.integers(2)]
        level = float(rng.uniform(0.3, 1.0)) if kind == "strength" else float(rng.uniform(0, 2))
        out.append({"joint": joint, "kind": kind, "level": round(level, 4), "friction_nm": round(level * torque[joint], 4) if kind == "friction" else 0.0})
    return out


def damaged(robot: str, condition: dict[str, Any]) -> Any:
    key = (robot, condition.get("arms", False))         # arms: the G1's arms freed
    if worker.get("robot") != key:
        walker, _ = realistic_walker(robot, arms=key[1])
        m = walker.model
        dofs = m.jnt_dofadr[m.actuator_trnid[: walker.legs, 0]]
        worker.update(robot=key, walker=walker, dofs=dofs, friction=m.dof_frictionloss[dofs].copy(), default=walker.default.copy(), mu=walker.friction,
                      mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), gravity=m.opt.gravity.copy(), pose=(m.body_pos.copy(), m.body_quat.copy()),
                      physics=(m.dof_armature.copy(), m.dof_damping.copy(), m.geom_solref.copy(), int(m.opt.integrator), int(m.opt.cone)))
    w, dofs = worker["walker"], worker["dofs"]
    w.model.actuator_gainprm[: w.legs, 0] = 1.0
    w.model.dof_frictionloss[dofs] = worker["friction"]
    w.default = worker["default"].copy()
    w.friction, w.down, w.lag, w.play = worker["mu"], None, 0, {}
    w.model.body_pos[:], w.model.body_quat[:] = worker["pose"]
    w.model.body_mass[:], w.model.body_inertia[:], w.model.opt.gravity[:] = worker["mass"], worker["inertia"], worker["gravity"]
    w.model.dof_armature[:], w.model.dof_damping[:], w.model.geom_solref[:], w.model.opt.integrator, w.model.opt.cone = worker["physics"]
    benign(w, condition.get("benign", {}))
    for f in condition.get("faults", [condition]):     # one fault, or several in different joints
        if f["kind"] == "strength":
            w.model.actuator_gainprm[f["joint"], 0] = f["level"]
        elif f["kind"] == "friction":
            w.model.dof_frictionloss[dofs[f["joint"]]] += f["friction_nm"]
        elif f["kind"] == "offset":                     # the joint's encoder reads `level` rad too high: the policy and the PD loop both see it
            w.default[f["joint"]] -= f["level"]
        elif f["kind"] == "delay":                      # every joint target `level` physics steps late
            w.lag = f["level"]
        elif f["kind"] == "play":                       # gear play: the motor turns freely over `level` rad either way before it pulls the joint
            w.play[f["joint"]] = f["level"]
        elif f["kind"] == "bend":                       # the link above the joint bent halfway by `level` rad about a horizontal axis of its own
            bend(w.model, int(w.model.jnt_bodyid[w.model.actuator_trnid[f["joint"], 0]]), f["level"], f["direction"])
    if w.play and condition.get("engine") is None:
        raise ValueError("gear play is simulated in PhysX only")
    w.advance = mujoco.mj_step if condition.get("engine") is None else engine()  # type: ignore[attr-defined]
    mujoco.mj_setConst(w.model, w.data)  # type: ignore[attr-defined]  # MuJoCo's constants derived from the masses, as changed (the data is reset after)
    return w


def bend(m: Any, body: int, angle: float, direction: float) -> None:
    """Rotate what hangs below a link's middle: the next joint's place and orientation in the link's frame."""
    turn, new = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, np.array([np.cos(direction), np.sin(direction), 0.0]), angle)  # type: ignore[attr-defined]
    moved = np.zeros(3)
    mujoco.mju_rotVecQuat(moved, m.body_pos[body] / 2, turn)  # type: ignore[attr-defined]
    m.body_pos[body] = m.body_pos[body] / 2 + moved
    mujoco.mju_mulQuat(new, turn, m.body_quat[body])  # type: ignore[attr-defined]
    m.body_quat[body] = new


def engine() -> Any:
    """The PhysX robot's step function, one engine per walker; imported here because PhysX is an optional dependency."""
    if worker.get("engine", (None,))[0] is not worker["walker"]:
        from robot.physx import PhysX
        worker["engine"] = (worker["walker"], PhysX(worker["walker"]).advance)
    return worker["engine"][1]


def benign(w: Any, b: dict[str, Any]) -> None:
    """Changes a healthy robot meets: floor friction scaled; a slope (degrees, uphill direction), as tilted gravity read truly by the
    gravity sensor; a payload (kg) on the pelvis, which carries the upper body; every body's mass and inertia scaled by 0.9-1.1 from a seed;
    a wrong physics model (`physics`)."""
    m = w.model
    w.friction *= b.get("floor", 1.0)
    if "slope" in b:
        a, phi = np.radians(b["slope"]), b["direction"]
        w.down = np.array([-np.sin(a) * np.cos(phi), -np.sin(a) * np.sin(phi), -np.cos(a)])
        m.opt.gravity[:] = 9.81 * w.down
    if "payload" in b:
        m.body_mass[m.body("pelvis").id] += b["payload"]
    if "masses" in b:
        scale = np.random.default_rng(b["masses"]).uniform(0.9, 1.1, m.nbody)
        m.body_mass[:] *= scale
        m.body_inertia[:] *= scale[:, None]
    if "physics" in b:
        physics(m, w.legs, b["physics"])


def physics(m: Any, legs: int, p: dict[str, float]) -> None:
    """Leg armature scaled, leg damping set (N m s/rad), every contact's time constant set (s), the implicit-fast integrator and the
    elliptic friction cone in place of Euler and the pyramid."""
    dofs = m.jnt_dofadr[m.actuator_trnid[:legs, 0]]
    m.dof_armature[dofs] *= p["armature"]
    m.dof_damping[dofs] = p["damping"]
    m.geom_solref[:, 0] = p["contact"]
    m.opt.integrator, m.opt.cone = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC  # type: ignore[attr-defined]


def quiet_torques(robot: str) -> list[float]:
    """Each leg joint's mean |torque| in healthy quiet walking (N m), as this stage measured it: the unit of friction in every later stage."""
    return read_json(OUT)[robot]["plan"]["torque"]


def quiet_torque(task: tuple[str, int]) -> np.ndarray:
    """Each leg joint's mean |torque| over one healthy quiet walk."""
    robot, seed = task
    walker = damaged(robot, {"kind": "healthy"})
    run = build_episode(walker, seed, None, True)
    return np.mean([np.abs(run.step()["torque"]) for _ in range(HORIZON)], 0)


def walk(task: tuple[str, dict[str, Any], int]) -> dict[str, Any]:
    """One quiet walk: whether it fell, and per second after SETTLE the mean felt-velocity error, mean |gap| and mean signed gap per joint."""
    robot, condition, seed = task
    walker = damaged(robot, condition)
    run = build_episode(walker, seed, None, True)
    command, seconds, buffer = walker.cmd.copy(), [], []
    for i in range(HORIZON):
        target = walker.target.copy()
        row = run.step()
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return {"seed": seed, "fell": True, "seconds": seconds}
        buffer.append([np.linalg.norm(row["felt_v"][:2] - command[:2]), *(target - row["q"][: walker.legs])])
        if (i + 1) % CTRL_HZ == 0:
            if i + 1 > SETTLE * CTRL_HZ:
                b = np.array(buffer)
                seconds.append(np.round([b[:, 0].mean(), *np.abs(b[:, 1:]).mean(0), *b[:, 1:].mean(0)], 6).tolist())
            buffer = []
    return {"seed": seed, "fell": False, "seconds": seconds}


def pushed(task: tuple[str, dict[str, Any], int]) -> int:
    """Whether the frozen walker alone falls within the run after a STRENGTH push."""
    robot, condition, seed = task
    walker = damaged(robot, condition)
    run = build_episode(walker, seed, STRENGTH, True)
    for _ in range(HORIZON):
        now = run.step(observe=False)
        if fallen(now["height"], now["tilt"], walker.fall_height):
            return 1
    return 0


def record(task: tuple[Any, ...]) -> dict[str, Any]:
    """(robot, condition index, condition, whether to push[, first seed])."""
    robot, c, condition, push, *first = task
    base = first[0] if first else SEED[robot]
    walks = [walk((robot, condition, base + 100_000 + 100 * c + i)) for i in range(WALKS)]
    falls = [pushed((robot, condition, base + 10_000 + i)) for i in range(PUSHES)] if push else None
    return {"condition": c, "falls": falls, "walks": walks}


def windows(walks: list[dict[str, Any]], seconds: int, limit: int = 8) -> list[np.ndarray]:
    """Mean readings over consecutive, non-overlapping windows of `seconds` of upright quiet walking (at most `limit`)."""
    stream = np.array([s for w in walks for s in w["seconds"]])
    n = min(limit, len(stream) // seconds)
    return [stream[i * seconds : (i + 1) * seconds].mean(0) for i in range(n)]


def ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    x1 = np.c_[x, np.ones(len(x))]
    penalty = alpha * np.eye(x1.shape[1])
    penalty[-1, -1] = 0
    return np.linalg.solve(x1.T @ x1 + penalty, x1.T @ y)


def fitted(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Ridge with its penalty chosen by leave-one-group-out error among the training groups."""
    def error(alpha: float) -> float:
        errs = []
        for g in np.unique(groups):
            w = ridge(x[groups != g], y[groups != g], alpha)
            errs.append(np.mean((np.c_[x[groups == g], np.ones((groups == g).sum())] @ w - y[groups == g]) ** 2))
        return float(np.mean(errs))
    return ridge(x, y, min(ALPHAS, key=error))


def judged(names: list[str], conds: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each condition's danger against the first (healthy) condition on the same pushes, and whether it is dangerous and silent."""
    healthy = np.array(rows[0]["falls"])
    per: list[dict[str, Any]] = []
    for cond, row in zip(conds, rows, strict=True):
        falls = healthy if row["falls"] is None else np.array(row["falls"])
        c = compare(falls.astype(bool), healthy.astype(bool), np.random.default_rng(0))
        delta = float(c["difference_in_fall_rate"])
        quiet_falls = sum(w["fell"] for w in row["walks"])
        per.append({"delta": delta, "dangerous": bool(at_least(delta, DANGER)) and c["mcnemar_p"] < 0.05, "silent": quiet_falls == 0, "quiet_falls": quiet_falls,
                    "group": "healthy" if cond["joint"] is None else joint_type(names[cond["joint"]])})
    return per


def analysed(names: list[str], conds: list[dict[str, Any]], rows: list[dict[str, Any]], reference: list[dict[str, Any]]) -> dict[str, Any]:
    per = judged(names, conds, rows)
    dangerous = [p for p in per if p["dangerous"]]
    silent_dangerous = sum(p["silent"] for p in dangerous)
    masking = {"dangerous": len(dangerous), "silent": silent_dangerous,
               "share": round(silent_dangerous / len(dangerous), 4) if dangerous else None,
               "ci95": np.round(binomtest(silent_dangerous, len(dangerous)).proportion_ci(), 4).tolist() if dangerous else None}

    ref = np.array([s for w in reference[: REFERENCE // 2] for s in w["seconds"]])
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    types = sorted({p["group"] for p in per} - {"healthy"})
    fold = {}
    for i, c in enumerate(i for i, p in enumerate(per) if p["group"] == "healthy"):
        fold[c] = types[i % len(types)]                                   # healthy conditions are spread over the folds
    group = np.array([fold.get(i, p["group"]) for i, p in enumerate(per)])
    delta = np.array([p["delta"] for p in per])
    silent = np.array([p["silent"] for p in per])
    out: dict[str, Any] = {}
    for seconds in WINDOWS:
        z = [[(w - mu) / sd for w in windows(row["walks"], seconds)] for row in rows]
        ref_b = [(w - mu) / sd for w in windows(reference[REFERENCE // 2 :], seconds, limit=10**6)]
        cid = np.array([i for i, ws in enumerate(z) for _ in ws])
        x = np.array([w for ws in z for w in ws])
        if len(x) == 0:
            continue
        predicted, alarmed = np.full(len(x), np.nan), np.zeros(len(x), bool)
        for g in types:                                                 # every fault kind is predicted by a model that never saw it
            train, test = group[cid] != g, group[cid] == g
            w = fitted(x[train], delta[cid][train], group[cid][train])
            predicted[test] = np.c_[x[test], np.ones(test.sum())] @ w
            line = np.quantile([np.r_[r, 1] @ w for r in ref_b], 0.95)   # 5% of healthy reference windows cross it
            alarmed[test] = predicted[test] > line
        anomaly = np.mean(x ** 2, 1)
        found = {"model": alarmed, "anomaly": anomaly > np.quantile([np.mean(r ** 2) for r in ref_b], 0.95)}
        cells: dict[str, Any] = {"windows": len(x), "reference_windows": len(ref_b)}
        keep = silent[cid]
        rho = spearmanr(predicted[keep], delta[cid][keep])
        rng = np.random.default_rng(0)
        silent_ids = np.flatnonzero(silent)
        boot = []
        for _ in range(1000):
            pick = rng.choice(silent_ids, len(silent_ids))
            mask = np.concatenate([np.flatnonzero(cid == c) for c in pick])
            boot.append(spearmanr(predicted[mask], delta[cid][mask]).statistic)  # type: ignore[attr-defined]
        cells["spearman_silent"] = {"rho": round(float(rho.statistic), 4), "ci95": np.nanquantile(boot, [0.025, 0.975]).round(4).tolist()}  # type: ignore[attr-defined]
        cells["mae_silent_points"] = round(float(np.mean(np.abs(predicted[keep] - delta[cid][keep]))) * 100, 2)
        target = np.array([per[c]["dangerous"] and per[c]["silent"] for c in cid])
        is_healthy = np.array([per[c]["group"] == "healthy" for c in cid])
        for name, hit in found.items():
            cells[name] = {"silent_dangerous_found": round(float(np.mean(hit[target])), 4) if target.any() else None,
                           "healthy_false_alarm": round(float(np.mean(hit[is_healthy])), 4) if is_healthy.any() else None}
        out[str(seconds)] = cells
    first = next((s for s, c in out.items() if flag_rule(c["model"]["silent_dangerous_found"], c["model"]["healthy_false_alarm"])), None)
    top = out[str(WINDOWS[-1])]["spearman_silent"] if str(WINDOWS[-1]) in out else None
    return {"conditions": per, "masking": masking, "by_window": out,
            "verdicts": {"st1": masking["ci95"] is not None and masking["ci95"][0] > 0.10,
                         "st2": top is not None and top["rho"] >= 0.5 and top["ci95"][0] > 0.3,
                         "st3_seconds": first}}


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        walker = realistic_walker(robot)[0]
        names = [walker.model.actuator(i).name for i in range(walker.legs)]
        with ProcessPoolExecutor(5, initializer=start_worker) as pool:
            torque = np.mean(list(pool.map(quiet_torque, [(robot, s) for s in range(5)])), 0).round(3).tolist()
        conds = conditions(robot, torque)
        plan = {"robot": robot, "torque": torque, "conditions": conds, "pushes": PUSHES, "walks": WALKS}
        progress = Checkpoint(ROOT / f"{robot}.json", plan)
        tasks = [(robot, c, cond, c == 0 or cond["joint"] is not None) for c, cond in enumerate(conds)]
        rows = progress.collect_in("rows", tasks, record, workers)
        reference = Checkpoint(ROOT / f"{robot}-reference.json", {"robot": robot, "n": REFERENCE}).collect_in(
            "rows", [(robot, {"kind": "healthy"}, SEED[robot] + 50_000 + i) for i in range(REFERENCE)], walk, workers)
        result[robot] = {"plan": plan, "joints": names} | analysed(names, conds, rows, reference)
        write_json(OUT, result)
        print(robot, result[robot]["masking"], result[robot]["verdicts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
