"""Stage O: the robot notices what changed from 1.5 s of walking and learns which correction and response to use.

Protocol in report/notes.md. Each episode hides a load, a slippery floor and a weak knee motor, drawn at random. The robot walks
1.5 s, reads only its own sensors and commands, then commits to a correction of its joint gains and a recovery response. Practice
runs in simulation: from the 1.5 s state every correction is tried to the alarm, and from each alarm every response.

    python -m robot.notice
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import mujoco
import numpy as np

from robot.checkpoint import Checkpoint, write_json
from robot.learn import compare
from robot.paths import DATA, RESULTS
from robot.realistic_search import PRACTICE_FORCES, TEST_STRENGTH, realistic_walker
from robot.selector import MODELS, cross_validated, menu, policy
from robot.sensors import TriggerWatch, threshold_matching
from robot.support.score import held_score
from robot.validation import HORIZON, build_episode, recovery_outcome, walk_baseline
from robot.walker import CTRL_HZ, Walker, fallen

ROOT = DATA / "notice"
LEFT_KNEE, RIGHT_KNEE = 3, 9
LOADS, FLOORS, WEAK = (0, 12), (1.0, 0.35), (None, LEFT_KNEE, RIGHT_KNEE)
WEAK_GAIN = 0.6
CORRECTIONS = {"none": {}, "all_1.25": {"all": 1.25}, "all_1.5": {"all": 1.5}, "left_knee": {LEFT_KNEE: 1.6}, "right_knee": {RIGHT_KNEE: 1.6}}
RESPONSES = ("carry_on", "quicker", "realistic_0")
ACTIONS = [f"{c}+{r}" for c in CORRECTIONS for r in RESPONSES]
DECIDE = int(1.5 * CTRL_HZ)
COHORTS = {"practice": (820_000, 3000), "test": (825_000, 600), "practice2": (830_000, 3000), "test2": (833_000, 2400)}
STAGES = {"o": (("practice",), "test", ""), "o2": (("practice", "practice2"), "test2", "-o2")}
CALIBRATION, CHUNK = range(826_000, 826_060), 50


class Body:
    """The G1 with its hidden changes. Only the simulator and the scorer see `truth`."""

    def __init__(self) -> None:
        self.walker, _ = realistic_walker("g1")
        w = self.walker
        self.kp, self.kd = w.kp.copy(), w.kd.copy()
        self.pelvis = w.model.body("pelvis").id
        self.base = float(w.model.body_mass[self.pelvis])
        self.levers = {name: lever for name, lever in menu("g1").items() if name in RESPONSES}

    def hide(self, truth: dict[str, Any]) -> None:
        w = self.walker
        w.model.body_mass[self.pelvis] = self.base + truth["load"]
        mujoco.mj_setConst(w.model, w.data)  # type: ignore[attr-defined]
        w.friction = truth["floor"]
        w.model.actuator_gainprm[:, 0] = 1.0
        if truth["weak"] is not None:
            w.model.actuator_gainprm[truth["weak"], 0] = WEAK_GAIN

    def correct(self, name: str) -> None:
        factor = np.ones(len(self.kp), np.float32)
        for joint, value in CORRECTIONS[name].items():
            if joint == "all":
                factor[:] = value
            else:
                factor[joint] = value
        self.walker.kp, self.walker.kd = self.kp * factor, self.kd * factor


def truth_of(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng([seed, 5])
    return {"load": LOADS[rng.integers(2)], "floor": FLOORS[rng.integers(2)], "weak": WEAK[rng.integers(3)]}


def reading(rows: list[dict[str, Any]], command: np.ndarray, walker: Walker) -> np.ndarray:
    """What the robot senses over 0.5–1.5 s of walking: joint angles, their spread, how far they lag their targets, the torques it
    commands, felt velocity against its command, gyro spread, gravity reading and foot contact. No mass, friction or motor label."""
    q = np.array([r["q"] for r in rows])
    lag = np.array([r["target"] - r["q"] for r in rows])
    ctrl = np.abs([r["ctrl"] for r in rows])
    felt, gyro = np.array([r["felt_v"] for r in rows]), np.array([r["gyro"] for r in rows])
    return np.concatenate(
        [
            q.mean(0) - walker.default,
            q.std(0),
            lag.mean(0),
            np.abs(lag).mean(0),
            0.02 * ctrl.mean(0),
            felt.mean(0) - command,
            felt.std(0),
            gyro.std(0),
            np.mean([r["gravity"] for r in rows], 0),
            np.mean([r["foot_force"] > 0 for r in rows], 0),
            command,
        ]
    ).astype(np.float32)


def step(run: Any) -> dict[str, Any]:
    w = run.walker
    target = w.target.copy()
    row = run.step()
    return row | {"target": target, "ctrl": w.data.ctrl.copy()}


def calibrated(name: str) -> dict[str, Any]:
    """The sensor study's gyro rule (3 of 60 quiet walks over the threshold) with this correction, no hidden change."""
    body = Body()
    body.hide({"load": 0, "floor": 1.0, "weak": None})
    body.correct(name)
    peaks = []
    for seed in CALIBRATION:
        watch, _, fall, _ = walk_baseline(build_episode(body.walker, seed, None, True), np.inf, np.inf)
        if fall is not None:
            raise ValueError(f"Calibration walk fell at seed {seed}")
        peaks.append(float(held_score(watch.tilt).max(initial=-np.inf)))
    threshold, hits = threshold_matching(peaks, len(peaks) // 20)
    return {"gyro": threshold, "hits": hits, "peaks": peaks}


def episode(body: Body, thresholds: dict[str, float], seed: int, strength: float) -> dict[str, Any]:
    """Every correction from the 1.5 s state, and every response from each correction's alarm: each action's fall row."""
    w, truth = body.walker, truth_of(seed)
    body.hide(truth)
    body.correct("none")
    run = build_episode(w, seed, strength, True)
    command, rows = w.cmd.copy(), []
    for i in range(DECIDE):
        rows.append(step(run))
        if fallen(rows[-1]["height"], rows[-1]["tilt"]):
            return {"seed": seed, "strength": strength, "truth": truth, "x": None, "falls": dict.fromkeys(ACTIONS, i)}
    x, at, falls = reading(rows[CTRL_HZ // 2 :], command, w), run.save(), {}
    for name in CORRECTIONS:
        run.load(at)
        body.correct(name)
        watch, outcome = TriggerWatch(np.inf, thresholds[name], None), dict.fromkeys(RESPONSES)
        for i in range(DECIDE, HORIZON):
            row = run.step()
            if fallen(row["height"], row["tilt"]):
                outcome = dict.fromkeys(RESPONSES, i)
                break
            if "gyro" in watch.see(row):
                snapshot = (run.save(), row["felt_v"].copy(), i)
                outcome = {r: recovery_outcome(run, snapshot, body.levers[r], command, None, [])["fall_row"] for r in RESPONSES}
                break
        falls |= {f"{name}+{r}": outcome[r] for r in RESPONSES}
    return {"seed": seed, "strength": strength, "truth": truth, "x": x.tolist(), "falls": falls}


def cases(cohort: str) -> list[tuple[int, float]]:
    seed, n = COHORTS[cohort]
    if cohort.startswith("test"):
        return [(s, TEST_STRENGTH["g1"]) for s in range(seed, seed + n)]
    forces = np.random.default_rng([seed, 3]).uniform(*PRACTICE_FORCES["g1"], n)
    return [(seed + i, float(f)) for i, f in enumerate(forces)]


def record(task: tuple[str, int, dict[str, float]]) -> list[dict[str, Any]]:
    cohort, start, thresholds = task
    body = Body()
    todo = cases(cohort)[start : start + CHUNK]
    progress = Checkpoint(ROOT / f"{cohort}-{start}.json", {"actions": ACTIONS, "thresholds": thresholds, "cases": todo})
    return progress.collect("rows", todo, lambda c: episode(body, thresholds, *c))


def label(truth: dict[str, Any]) -> str:
    return f"load {truth['load']}, floor {truth['floor']}, weak {({None: 'none', LEFT_KNEE: 'left', RIGHT_KNEE: 'right'})[truth['weak']]}"


def tables(practice: list[dict[str, Any]], test: list[dict[str, Any]], calibration: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    read = [r for r in practice if r["x"] is not None]
    x = np.array([r["x"] for r in read], np.float32)
    y = np.array([[r["falls"][a] is not None for a in ACTIONS] for r in read], np.float32)
    single = int(np.argmin(y.sum(0)))
    told = {c: int(np.argmin(y[[label(r["truth"]) == c for r in read]].sum(0))) for c in sorted({label(r["truth"]) for r in read})}
    cv = {model: cross_validated(x, y, model) for model in ("single", *MODELS)}
    chosen = min(cv, key=lambda m: (cv[m], ["single", *MODELS].index(m)))
    choose = policy(x, y, chosen)
    fell = {a: np.array([r["falls"][a] is not None for r in test]) for a in ACTIONS}
    picks = [ACTIONS[int(choose(np.array([r["x"]], np.float32))[0])] if r["x"] is not None else ACTIONS[single] for r in test]
    fell["learned"] = np.array([r["falls"][p] is not None for r, p in zip(test, picks, strict=True)])
    fell["told"] = np.array([r["falls"][ACTIONS[told.get(label(r["truth"]), single)]] is not None for r in test])
    conditions = sorted({label(r["truth"]) for r in test})
    by = {c: [i for i, r in enumerate(test) if label(r["truth"]) == c] for c in conditions}
    result = {
        "calibration": {k: {"gyro": v["gyro"], "hits": v["hits"]} for k, v in calibration.items()},
        "practice": {
            "episodes": len(practice),
            "read": len(read),
            "best_single": ACTIONS[single],
            "cross_validated_falls": cv,
            "model": chosen,
            "told": {c: ACTIONS[a] for c, a in told.items()},
        },
        "test": {
            "episodes": len(test),
            "falls": {k: int(v.sum()) for k, v in fell.items()},
            "learned_vs_best_single": compare(fell["learned"], fell[ACTIONS[single]], rng),
            "learned_vs_told": compare(fell["learned"], fell["told"], rng),
            "by_condition": {
                c: {
                    "episodes": len(i),
                    "best_single": int(fell[ACTIONS[single]][i].sum()),
                    "learned": int(fell["learned"][i].sum()),
                    "told": int(fell["told"][i].sum()),
                    "learned_picks": {a: [picks[k] for k in i].count(a) for a in ACTIONS if a in [picks[k] for k in i]},
                }
                for c, i in by.items()
            },
        },
    }
    s = result["test"]["learned_vs_best_single"]
    result["success"] = s["difference_in_fall_rate"] < 0 and s["mcnemar_p"] < 0.05
    return result


def run(stage: str, workers: int) -> None:
    practise, testing, suffix = STAGES[stage]
    with ProcessPoolExecutor(workers) as pool:
        calibration = dict(zip(CORRECTIONS, pool.map(calibrated, CORRECTIONS), strict=True))
        thresholds = {k: v["gyro"] for k, v in calibration.items()}
        print(thresholds, flush=True)
        tasks = [(cohort, start, thresholds) for cohort in (*practise, testing) for start in range(0, COHORTS[cohort][1], CHUNK)]
        chunks = list(pool.map(record, tasks))
    practice = [r for (cohort, _, _), chunk in zip(tasks, chunks, strict=True) if cohort != testing for r in chunk]
    test = [r for (cohort, _, _), chunk in zip(tasks, chunks, strict=True) if cohort == testing for r in chunk]
    result = tables(practice, test, calibration)
    trials = RESULTS / f"notice{suffix}-trials.json.gz"
    trials.write_bytes(gzip.compress(json.dumps({"calibration": calibration, "practice": practice, "test": test}).encode(), mtime=0))
    write_json(RESULTS / f"notice{suffix}.json", result)
    print(result["test"]["falls"], result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="o")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stage, args.workers)
