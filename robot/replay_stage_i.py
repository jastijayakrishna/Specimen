"""Reproduce a published Stage I pair from the pinned CPU assets and bundled CSV."""

import argparse
import csv
import hashlib

import numpy as np

from robot.checkpoint import read_json
from robot.levers import branch, lever
from robot.paths import GYM, RESULTS
from robot.self_found import KNOBS, response
from robot.self_found import OUT as STAGE_I
from robot.sensors import forward
from robot.walker import CTRL_HZ, Walker

CHECKPOINTS = {
    "g1": (90000, "cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d"),
    "h1": (130000, "44a0fbceb81f3877833ae9a398d039bea1759cb0d3c8188181013885f70589eb"),
}


def replay(robot: str) -> None:
    """Verify asset SHA-256, alarm timing, and paired fall times for the published `robot` pair."""
    seed, expected_hash = CHECKPOINTS[robot]
    checkpoint = GYM / "deploy" / "pre_train" / robot / "motion.pt"
    with checkpoint.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Unexpected checkpoint hash for {checkpoint}")
    with (RESULTS / "humanoid_recovery_trials.csv").open(newline="", encoding="utf-8") as source:
        published = next(row for row in csv.DictReader(source) if row["robot"] == robot.upper() and int(row["seed"]) == seed)
    if robot == "g1":
        threshold = read_json(RESULTS / "alarms.json")["threshold"]["velocity"]
    else:
        threshold = read_json(RESULTS / "h1.json")["threshold_m_per_s"]
    knobs = read_json(STAGE_I)[robot]["practices"]["self_found_0"]["knobs"]
    run, alarms, _ = forward(Walker(robot), seed, float(published["push_m_s"]), None, threshold, np.inf, None)
    state, felt, alarm = alarms["velocity"]
    if (run.at, alarm) != (int(published["push_row"]), int(published["alarm_row"])):
        raise ValueError("Push or alarm timing differs from the bundled trial")
    run.load(state)
    times = branch(run, [lever(), response([knobs[name] for name in KNOBS])], felt, 10 * CTRL_HZ)
    expected = [float(published[name] or "nan") for name in ("carry_on", "self_found_0")]
    if not np.array_equal(times, expected, equal_nan=True):
        raise ValueError(f"Fall times differ: expected {expected}, obtained {times}")
    print(f"{robot.upper()} seed {seed}, alarm {alarm}: carry on / response fall times {times.tolist()} s")


def main() -> None:
    """CLI entrypoint for replaying one published Stage I pair or watching it live in MuJoCo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", nargs="?", choices=CHECKPOINTS, default="g1")
    parser.add_argument("--watch", action="store_true", help="Open the live 3D MuJoCo viewer instead of headless verification")
    parser.add_argument("--action", default="self_found_0", help="Controller to run on alarm when using --watch")
    args = parser.parse_args()
    if args.watch:
        from robot.watch import watch_episode

        with (RESULTS / "humanoid_recovery_trials.csv").open(newline="", encoding="utf-8") as source:
            published = next(row for row in csv.DictReader(source) if row["robot"] == args.robot.upper() and int(row["seed"]) == CHECKPOINTS[args.robot][0])
        watch_episode(robot=args.robot, seed=CHECKPOINTS[args.robot][0], mishap="push", strength=float(published["push_m_s"]), action=args.action)
    else:
        replay(args.robot)


if __name__ == "__main__":
    main()
