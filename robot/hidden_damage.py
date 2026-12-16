"""Stage DV: hidden damage, danger against visibility. A left knee is weakened or given friction, unknown to the robot; is there damage
that raises push falls while quiet walking still looks normal? Protocol in report/notes.md.

    python -m robot.hidden_damage --workers 10
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

from robot.checkpoint import Checkpoint, write_json
from robot.core import HORIZON, build_episode, lever, realistic_walker, respond, to_alarm, tracking_error
from robot.paths import DATA, RESULTS
from robot.selector import menu
from robot.stats import compare
from robot.walker import fallen

ROOT, OUT = DATA / "hidden_damage", RESULTS / "hidden-damage.json"
KNEE = 3                                                  # the left knee's actuator on the G1 and the H1
KNEE_TORQUE = {"g1": 8.7, "h1": 29.0}                     # mean |knee torque| in quiet walking, N m (throwaway seeds 0-4)
LEVELS = [("healthy", 1.0)] + [("strength", s) for s in (0.8, 0.6, 0.5, 0.4, 0.3, 0.2)] + [("friction", f) for f in (0.25, 0.5, 1.0, 2.0)]
QUIET_SEED, REFERENCE_SEED, QUIET_N = 970_000, 970_100, 60
SCREEN_SEED, SCREEN_N, SCREEN = 971_000, 64, (1.0, 1.25, 1.5)
PUSH_SEED, PUSH_N, CHUNK = 972_000, 512, 32
ALPHA = 0.05 / (len(LEVELS) - 1)

state: dict[str, Any] = {}


def damaged(robot: str, kind: str, level: float) -> tuple[Any, float]:
    """The realistic walker with one hidden change to its left knee, and its healthy gyro threshold."""
    if state.get("robot") != robot:
        walker, gyro = realistic_walker(robot)
        dof = int(walker.model.jnt_dofadr[walker.model.actuator_trnid[KNEE, 0]])
        state.update(robot=robot, walker=walker, gyro=gyro, dof=dof, friction=float(walker.model.dof_frictionloss[dof]))
    w, dof = state["walker"], state["dof"]
    w.model.actuator_gainprm[KNEE, 0] = level if kind == "strength" else 1.0
    w.model.dof_frictionloss[dof] = state["friction"] + (level * KNEE_TORQUE[robot] if kind == "friction" else 0.0)
    return w, state["gyro"]


def quiet(task: tuple[str, str, float, int]) -> dict[str, Any]:
    """One quiet walk: whether it fell, its mean tracking error, and each joint's mean gap between target and measured angle."""
    robot, kind, level, seed = task
    walker, _ = damaged(robot, kind, level)
    run = build_episode(walker, seed, None, True)
    command, errors, gaps = walker.cmd.copy(), [], []
    for _ in range(HORIZON):
        target = walker.target.copy()
        row = run.step()
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return {"seed": seed, "fell": True}
        errors.append(tracking_error(walker, command))
        gaps.append(np.abs(target - row["q"][: len(target)]))
    return {"seed": seed, "fell": False, "tracking": float(np.mean(errors)), "gap": np.mean(gaps, 0).tolist()}


def push(task: tuple[str, str, float, float, int]) -> dict[str, Any]:
    """One push: whether the walker alone falls, and whether it falls with the knob response at the healthy alarm."""
    robot, kind, level, strength, seed = task
    walker, gyro = damaged(robot, kind, level)
    alarm, fall = to_alarm(build_episode(walker, seed, strength, True), gyro)
    if alarm is None:
        return {"seed": seed, "alone": fall is not None, "knob": fall is not None}
    return {"seed": seed, "alone": respond(alarm, lever()) is not None, "knob": respond(alarm, menu(robot)["realistic_0"]) is not None}


def unaided(task: tuple[str, float, int]) -> bool:
    robot, strength, seed = task
    return push((robot, "healthy", 1.0, strength, seed))["alone"]


def record(task: tuple[str, str, float, float, int]) -> list[dict[str, Any]]:
    robot, kind, level, strength, start = task
    todo = list(range(PUSH_SEED + start, PUSH_SEED + min(start + CHUNK, PUSH_N)))
    return Checkpoint(ROOT / f"{robot}-{kind}-{level}-{start}.json", {"strength": strength}).collect("rows", todo, lambda s: push((robot, kind, level, strength, s)))


def visible(walks: list[dict[str, Any]], healthy: list[dict[str, Any]]) -> dict[str, Any]:
    """Each monitor's p value against healthy reference walks on other seeds, as a robot compares today's walks with earlier ones."""
    fell, base = sum(w["fell"] for w in walks), sum(w["fell"] for w in healthy)
    out: dict[str, Any] = {"quiet_falls": fell, "owner_p": p_value(fisher_exact([[fell, len(walks) - fell], [base, len(healthy) - base]]))}
    up, ref = [w for w in walks if not w["fell"]], [w for w in healthy if not w["fell"]]
    if len(up) < 10:
        return out | {"behaviour_p": 0.0, "joint_p": 0.0, "note": "too few upright walks to compare: visible"}
    gaps, ref_gaps = np.array([w["gap"] for w in up]), np.array([w["gap"] for w in ref])
    joint = [p_value(mannwhitneyu(gaps[:, j], ref_gaps[:, j])) for j in range(gaps.shape[1])]
    tracking, ref_tracking = [w["tracking"] for w in up], [w["tracking"] for w in ref]
    return out | {
        "behaviour_p": p_value(mannwhitneyu(tracking, ref_tracking)), "tracking_change": float(np.mean(tracking) - np.mean(ref_tracking)),
        "joint_p": min(1.0, min(joint) * len(joint)), "joint": int(np.argmin(joint)), "gap_change": (gaps.mean(0) - ref_gaps.mean(0)).round(4).tolist(),
    }


def p_value(test: Any) -> float:
    return float(test.pvalue)


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    with ProcessPoolExecutor(workers) as pool:
        for robot in ("g1", "h1"):
            falls = {s: sum(pool.map(unaided, [(robot, s, SCREEN_SEED + i) for i in range(SCREEN_N)])) for s in SCREEN}
            strength = min(SCREEN, key=lambda s: abs(falls[s] - SCREEN_N / 2))
            print(robot, falls, strength, flush=True)
            reference = list(pool.map(quiet, [(robot, "healthy", 1.0, REFERENCE_SEED + i) for i in range(QUIET_N)]))
            levels: dict[str, Any] = {}
            for kind, level in LEVELS:
                walks = list(pool.map(quiet, [(robot, kind, level, QUIET_SEED + i) for i in range(QUIET_N)]))
                rows = [r for chunk in pool.map(record, [(robot, kind, level, strength, s) for s in range(0, PUSH_N, CHUNK)]) for r in chunk]
                levels[f"{kind} {level}"] = {"walks": walks, "pushes": rows}
            healthy = levels["healthy 1.0"]
            for data in levels.values():
                danger = {arm: compare(np.array([r[arm] for r in data["pushes"]]), np.array([r[arm] for r in healthy["pushes"]]), np.random.default_rng(0)) for arm in ("alone", "knob")}
                seen = visible(data["walks"], reference)
                dangerous = danger["alone"]["difference_in_fall_rate"] > 0 and danger["alone"]["mcnemar_p"] < ALPHA
                data["verdict"] = {"danger": danger, "visibility": seen, "dangerous": dangerous} | {
                    f"hidden_from_{m}": dangerous and seen[f"{m}_p"] >= ALPHA for m in ("owner", "behaviour", "joint")}
            result[robot] = {"screen": {str(s): int(f) for s, f in falls.items()}, "strength": strength,
                             "healthy_falls": {arm: sum(r[arm] for r in healthy["pushes"]) for arm in ("alone", "knob")},
                             "levels": {n: d.get("verdict", {}) | {"falls": {arm: sum(r[arm] for r in d["pushes"]) for arm in ("alone", "knob")}} for n, d in levels.items()},
                             "walks": {n: d["walks"] for n, d in levels.items()} | {"reference": reference}}
            write_json(OUT, result)
    for robot, r in result.items():
        print(robot, {n: (v["falls"], v.get("dangerous"), {m: v.get(f"hidden_from_{m}") for m in ("owner", "behaviour", "joint")}) for n, v in r["levels"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
