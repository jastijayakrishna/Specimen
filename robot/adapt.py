"""Five-walk G1 adaptation pilot. Run with python -m robot.adapt."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.locks import one_walker
from robot.paths import RESULTS
from robot.practice import pick
from robot.sensor_factorial import freeze_plan
from robot.speed_transfer import ARCHIVE, MENU, NAMES, TARGET, best, counts, push, quiet_case
from robot.validation import RAW, runtime_signature
from robot.walker import Walker

SOURCE = RESULTS / "speed-transfer.json"
ROOT = RAW / "frame-adaptation"
CHECKS = (0, 1, 3, 5)
METHODS = ("reuse", "memory", "fresh", "fall_only", "adapt")
ROTATIONS = np.array([np.linalg.matrix_power([[0, -1], [1, 0]], i) for i in range(4)])


def correction(samples: list[list[float]]) -> int:
    """Fit the quarter-turn that best aligns observed motion with forward travel."""
    if not samples:
        return 0
    mean = np.mean(samples, axis=0)
    if not np.isfinite(mean).all() or np.linalg.norm(mean) < 0.1:
        return 0
    return int(np.argmax((ROTATIONS @ mean)[:, 0]))


class FrameWalker(Walker):
    """Inject a frame error only at the estimated velocity interface."""

    def __init__(self, turns: int):
        super().__init__("g1", noise=1)
        self.rotation = ROTATIONS[turns]
        self.samples: list[list[float]] = []

    def reset(self, cmd: np.ndarray) -> None:
        super().reset(cmd)
        self.samples.clear()

    def felt_velocity(self, q, qd, gyro, foot_force):
        value = super().felt_velocity(q, qd, gyro, foot_force)
        if value is not None:
            value[:2] = self.rotation @ value[:2]
            if 1 < self.data.time <= 2:
                self.samples.append(value[:2].tolist())
        return value


def move(name: str, turns: int) -> tuple[Any, ...]:
    command, *settings = MENU[name]

    def aligned(cmd, velocity):
        corrected = velocity.copy()
        corrected[:2] = ROTATIONS[turns] @ velocity[:2]
        return command(cmd, corrected)

    return (aligned, *settings)


def policy(method, prior, history, practice_seed=None):
    """Only completed experiences enter a decision. No simulator labels or alternative outcomes."""
    if method not in METHODS:
        raise ValueError(f"Unknown learner {method}")
    name = best(prior) if method != "fresh" else "carry_on"
    turns = 0
    if method in ("fresh", "memory"):
        records = history if method == "fresh" else prior + history
        if practice_seed is None:
            name = best(records)
        else:
            tries, up = counts(records)
            name = NAMES[pick(len(history), tries, up, np.random.default_rng([practice_seed, 2]))]
    if method in ("adapt", "fresh"):
        turns = correction([r["velocity"] for r in history if r["velocity"] is not None])
    if method == "fall_only":
        mistakes = sum(r["falls"][name] for r in history if r["alarm"] is not None)
        turns = 2 * (mistakes % 2)
    return name, turns


def label(choice):
    name, turns = choice
    return name if name == "carry_on" else f"{name}_{turns}"


def train(walker, gyro, prior, first):
    histories = {method: [] for method in METHODS}
    policies = {method: [] for method in METHODS}
    for i in range(6):
        if i in CHECKS:
            for method, history in histories.items():
                policies[method].append(label(policy(method, prior, history)))
        if i == 5:
            break
        seed = first + i
        choices = {m: policy(m, prior, h, seed) for m, h in histories.items()}
        menu = {label(c): move(*c) for c in choices.values()}
        row = push(walker, seed, TARGET, 1.25, gyro, menu, menu=menu)
        velocity = np.mean(walker.samples, axis=0).tolist() if walker.samples else None
        for method, choice in choices.items():
            name, turns = choice
            histories[method].append(
                {
                    "seed": seed,
                    "alarm": row["alarm"],
                    "velocity": velocity,
                    "turns": turns,
                    "falls": {name: row["falls"][label(choice)]},
                }
            )
    return {"first": first, "policies": policies, "history": histories}


def summarize(blocks, rows, quiet):
    result = {}
    for method in METHODS:
        curves = [[sum(r["falls"][key] for r in rows) for key in b["policies"][method]] for b in blocks]
        costs = [sum(next(iter(r["falls"].values())) for r in b["history"][method]) for b in blocks]
        keys = [b["policies"][method][-1] for b in blocks]
        result[method] = {
            "falls": curves,
            "mean": np.mean(curves, axis=0).tolist(),
            "practice_falls": costs,
            "quiet_caused": [sum(q[k]["fall"] and not q["carry_on"]["fall"] for q in quiet) for k in keys],
        }
    gains = {}
    for method in METHODS[:-1]:
        diff = np.array(result[method]["falls"])[:, -1] - np.array(result["adapt"]["falls"])[:, -1]
        gains[method] = {"per_100": float(100 * diff.mean() / len(rows)), "wins": int(sum(diff > 0))}
    passed = all(gains[m]["per_100"] >= 5 and gains[m]["wins"] >= 3 for m in ("reuse", "fresh"))
    return {"methods": result, "gains": gains, "passed": passed and not any(result["adapt"]["quiet_caused"])}


def run(root: Path, turns: int):
    offset = {2: 0, 1: 10000}[turns]
    source = read_json(SOURCE)["trials"]
    spec = read_json(ARCHIVE)["g1"]["both"]
    gyro = spec["calibration"]["gyro"]
    plan = {
        "runtime": runtime_signature("g1", *sorted(Path(__file__).parent.rglob("*.py")), SOURCE, ARCHIVE),
        "turns": turns,
        "gyro": gyro,
        "speed": TARGET,
        "impulse": 1.25,
        "practice": [621000 + offset + 10 * i for i in range(4)],
        "test": [622000 + offset, 48],
        "quiet": [623000 + offset, 16],
        "checks": CHECKS,
        "rule": "At five, >=5 fewer falls per 100 and >=3/4 block wins versus each of reuse and fresh. Zero quiet harms.",
    }
    freeze_plan(root / "protocol.json", plan)
    progress = Checkpoint(root / "episodes.json", plan)
    walker = FrameWalker(plan["turns"])
    walker.estimate_contact(spec["contact_fit"]["indices"], spec["contact_fit"]["thresholds"])
    blocks = progress.collect("blocks", enumerate(plan["practice"]), lambda case: train(walker, gyro, source[f"source-{case[0]}"], case[1]))
    frozen = [b["policies"] for b in blocks]
    freeze_plan(root / "frozen.json", {"plan": plan, "policies": frozen})
    print("Policies frozen. Starting paired evaluation.", flush=True)
    menu = {"carry_on": MENU["carry_on"]}
    for policies in frozen:
        for curve in policies.values():
            for key in curve:
                if key not in menu:
                    name, turns = key.rsplit("_", 1)
                    menu[key] = move(name, int(turns))

    def evaluate(seed):
        row = push(walker, seed, TARGET, plan["impulse"], gyro, menu, menu=menu)
        return {key: row[key] for key in ("seed", "onset", "alarm", "falls")}

    first, n = plan["test"]
    rows = progress.collect("test", range(first, first + n), evaluate)
    first, n = plan["quiet"]
    quiet = progress.collect("quiet", range(first, first + n), lambda seed: quiet_case(walker, seed, gyro, menu))
    for cohort, key in ((rows, "test"), (quiet, "quiet")):
        start, size = plan[key]
        if [r["seed"] for r in cohort] != list(range(start, start + size)):
            raise ValueError(f"Unexpected {key} seeds")
    result = summarize(blocks, rows, quiet)
    write_json(root / "result.json", {"plan": plan, "trials": progress.rows, "result": result})
    print("Mean falls", {m: values["mean"] for m, values in result["methods"].items()}, "passed", result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=int, choices=(90, 180), default=180)
    degrees = parser.parse_args().degrees
    directory = ROOT / str(degrees)
    with one_walker(directory):
        run(directory, degrees // 90)
