"""Stage N: the robot learns, from its own practice, which response to use for each push from what it senses at the alarm.

Protocol in report/notes.md. Practice runs in simulation: every response on the menu is tried from the same alarm state. A network
learns each response's chance of a fall from the alarm reading; on fresh pushes the robot uses the response it rates safest.

    python -m robot.selector
"""

import argparse
import gzip
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import torch

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.learn import compare
from robot.levers import lever
from robot.paths import DATA, RESULTS
from robot.realistic_search import OUT_JSON as STAGE_K
from robot.realistic_search import PRACTICE_FORCES, TEST_STRENGTH, realistic_walker
from robot.self_found import KNOBS, response
from robot.self_found import OUT as STAGE_I
from robot.self_found import ROBOTS as STAGE_I_ROBOTS
from robot.sensors import TriggerWatch
from robot.validation import HORIZON, build_episode, recovery_outcome
from robot.walker import Walker, fallen

ROOT = DATA / "selector"
OUT, TRIALS = RESULTS / "selector.json", RESULTS / "selector-trials.json.gz"
PRACTICE_SEED, TEST_SEED = {"g1": 800_000, "h1": 803_000}, {"g1": 806_000, "h1": 807_000}
PRACTICE_N, TEST_N, CHUNK = 2000, 512, 50
MODELS = {"linear": (0, 1e-3), "net": (64, 1e-3), "net_strong_decay": (64, 1e-2)}
CURVE = (250, 500, 1000, 2000)


def menu(robot: str) -> dict[str, tuple[Any, ...]]:
    """Do nothing, the hand-written levers, Stage I's three responses and Stage K's three."""
    out = {"carry_on": lever()} | {k: v for k, v in STAGE_I_ROBOTS[robot][2].items() if k not in ("carry_on", "dummy_0")}
    for source in (read_json(STAGE_I)[robot]["practices"], read_json(STAGE_K)[robot]["practices"]):
        out |= {name: response([said["knobs"][k] for k in KNOBS]) for name, said in source.items()}
    return out


def sense(recent: deque, command: np.ndarray, walker: Walker) -> np.ndarray:
    """What the robot reads at the alarm and over the 0.1 s before it: no true height, tilt, force or onset."""
    now, before = recent[-1], recent[0]
    phase = 2 * np.pi * now["phase"]
    return np.concatenate(
        [
            now["felt_v"],
            now["gyro"],
            now["gravity"],
            [np.sin(phase), np.cos(phase)],
            now["foot_force"] > 0,
            command,
            now["q"] - walker.default,
            0.1 * now["qd"],
            np.mean([r["gyro"] for r in recent], axis=0),
            now["gravity"] - before["gravity"],
            now["felt_v"] - before["felt_v"],
        ]
    ).astype(np.float32)


def case(walker: Walker, gyro: float, levers: dict[str, tuple[Any, ...]], seed: int, strength: float) -> dict[str, Any]:
    """One push walked to its gyro alarm, the reading there, then every response branched from that state: each fall row (None: none)."""
    run = build_episode(walker, seed, strength, True)
    command = walker.cmd.copy()
    watch, recent = TriggerWatch(np.inf, gyro, None), deque(maxlen=6)
    for i in range(HORIZON):
        row = run.step()
        recent.append(row)
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return {"seed": seed, "strength": strength, "alarm": None, "falls": dict.fromkeys(levers, i)}
        if "gyro" in watch.see(row):
            x = sense(recent, command, walker)
            snapshot = (run.save(), row["felt_v"].copy(), i)
            falls = {name: recovery_outcome(run, snapshot, choice, command, None, [])["fall_row"] for name, choice in levers.items()}
            return {"seed": seed, "strength": strength, "alarm": i, "x": x.tolist(), "falls": falls}
    return {"seed": seed, "strength": strength, "alarm": None, "falls": dict.fromkeys(levers)}


def cases(robot: str, cohort: str) -> list[tuple[int, float]]:
    if cohort == "test":
        return [(s, TEST_STRENGTH[robot]) for s in range(TEST_SEED[robot], TEST_SEED[robot] + TEST_N)]
    forces = np.random.default_rng([PRACTICE_SEED[robot], 3]).uniform(*PRACTICE_FORCES[robot], PRACTICE_N)
    return [(PRACTICE_SEED[robot] + i, float(f)) for i, f in enumerate(forces)]


def record(task: tuple[str, str, int]) -> list[dict[str, Any]]:
    """One chunk of a cohort, checkpointed so a restart carries on."""
    robot, cohort, start = task
    walker, gyro = realistic_walker(robot)
    levers = menu(robot)
    todo = cases(robot, cohort)[start : start + CHUNK]
    progress = Checkpoint(ROOT / f"{robot}-{cohort}-{start}.json", {"choices": list(levers), "cases": todo})
    return progress.collect("rows", todo, lambda c: case(walker, gyro, levers, *c))


def fit(x: np.ndarray, y: np.ndarray, hidden: int, decay: float, seed: int) -> Any:
    """A network from the reading to each response's chance of a fall, trained on every response's outcome. Returns a predictor."""
    torch.manual_seed(seed)
    mean, scale = x.mean(0), x.std(0) + 1e-6
    layers = [torch.nn.Linear(x.shape[1], y.shape[1])] if not hidden else [torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, y.shape[1])]
    net = torch.nn.Sequential(*layers)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=decay)
    xt, yt = torch.tensor((x - mean) / scale), torch.tensor(y, dtype=torch.float32)
    for _ in range(400):
        optimizer.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(net(xt), yt).backward()
        optimizer.step()

    def predict(z: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor((z - mean) / scale, dtype=torch.float32))).numpy()

    return predict


def ensemble(x: np.ndarray, y: np.ndarray, model: str) -> Any:
    members = [fit(x, y, *MODELS[model], seed) for seed in range(5)]
    return lambda z: np.mean([m(z) for m in members], axis=0)


def arrays(rows: list[dict[str, Any]], names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    alarmed = [r for r in rows if r["alarm"] is not None]
    return np.array([r["x"] for r in alarmed], np.float32), np.array([[r["falls"][n] is not None for n in names] for r in alarmed], np.float32)


def policy(x: np.ndarray, y: np.ndarray, model: str) -> Any:
    """From practice: a function from readings to response indices. "single" is the response with the fewest practice falls."""
    if model == "single":
        best = int(np.argmin(y.sum(0)))
        return lambda z: np.full(len(z), best)
    predict = ensemble(x, y, model)
    return lambda z: predict(z).argmin(1)


def cross_validated(x: np.ndarray, y: np.ndarray, model: str, folds: int = 5) -> int:
    """Falls a policy makes on held-out practice pushes, five folds."""
    order = np.random.default_rng(0).permutation(len(x))
    falls = 0
    for part in np.array_split(order, folds):
        train = np.setdiff1d(order, part)
        pick = policy(x[train], y[train], model)(x[part])
        falls += int(y[part][np.arange(len(part)), pick].sum())
    return falls


def tables(rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rng = np.random.default_rng(0)
    for robot, cohorts in rows.items():
        names = list(menu(robot))
        x, y = arrays(cohorts["practice"], names)
        single = int(np.argmin(y.sum(0)))  # the best single response, chosen on practice
        cv = {model: cross_validated(x, y, model) for model in ("single", *MODELS)}
        chosen = min(cv, key=lambda m: (cv[m], ["single", *MODELS].index(m)))
        curve = {n: {m: cross_validated(x[:n], y[:n], m) for m in ("single", chosen)} for n in CURVE if n <= len(x)}
        choose = policy(x, y, chosen)
        test = cohorts["test"]
        fell = {n: np.array([r["falls"][n] is not None for r in test]) for n in names}
        picks = [names[int(choose(np.array([r["x"]], np.float32))[0])] if r["alarm"] is not None else names[single] for r in test]
        fell["selector"] = np.array([r["falls"][p] is not None for r, p in zip(test, picks, strict=True)])
        hindsight = np.all([fell[n] for n in names], axis=0)
        out[robot] = {
            "practice": {
                "pushes": len(cohorts["practice"]),
                "alarmed": len(x),
                "falls": dict(zip(names, map(int, y.sum(0)), strict=True)),
                "best_single": names[single],
                "cross_validated_falls": cv,
                "model": chosen,
                "learning_curve": curve,
            },
            "test": {
                "pushes": len(test),
                "alarmed": sum(r["alarm"] is not None for r in test),
                "falls": {n: int(f.sum()) for n, f in fell.items()},
                "hindsight_falls": int(hindsight.sum()),
                "picks": {n: picks.count(n) for n in names if n in picks},
                "selector_vs_best_single": compare(fell["selector"], fell[names[single]], rng),
                "selector_vs_each": {n: compare(fell["selector"], fell[n], rng) for n in names},
            },
        }
        s = out[robot]["test"]["selector_vs_best_single"]
        out[robot]["success"] = s["difference_in_fall_rate"] < 0 and s["mcnemar_p"] < 0.05
    return out


def run(workers: int) -> None:
    tasks = [(robot, cohort, start) for cohort in ("practice", "test") for robot in PRACTICE_SEED for start in range(0, PRACTICE_N if cohort == "practice" else TEST_N, CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        chunks = list(pool.map(record, tasks))
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {robot: {"practice": [], "test": []} for robot in PRACTICE_SEED}
    for (robot, cohort, _), chunk in zip(tasks, chunks, strict=True):
        rows[robot][cohort] += chunk
    TRIALS.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
    result = tables(rows)
    write_json(OUT, result)
    print({robot: {k: r["test"][k] for k in ("falls", "hindsight_falls")} | {"success": r["success"]} for robot, r in result.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
