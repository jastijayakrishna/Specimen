"""Print the seed study as markdown, from experiments/step1_detect/results/pilot/seeds.json (error level 1, five training seeds)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
R = json.loads(Path("experiments/step1_detect/results/pilot/seeds.json").read_text())
JOBS = ["PickCube-v1", "PushCube-v1", "StackCube-v1"]
NAMES = {"physics_checks": "Physics checks", "catch": "Catch, as specified",
         "catch_job_expect": "Catch, job's own expectation",
         "catch_job_expect_gripper_only": "same, gripper signals only",
         "catch_job_expect_with_fingertips": "same, plus fingertip sensor",
         "catch_job_expect_plus_physics": "Catch (own expectation) + physics checks"}


def spread(values):
    v = [100 * x for x in values if x is not None]
    return "–" if not v else f"{np.mean(v):.0f}% ({min(v):.0f}–{max(v):.0f})"


def table(rule):
    print("\n| Detector | Job | False alarms | Drops caught | Bump failures caught |")
    print("|---|---|---|---|---|")
    for name, label in NAMES.items():
        for job in JOBS:
            rows = []
            for seed in sorted(R, key=int):
                d = R[seed][job].get(name)
                if d is None:
                    continue
                rows.append(d if rule is None else d.get(rule))
            rows = [r for r in rows if r]
            if not rows:
                continue
            fa = spread([r["false_alarm_rate@calibrated"] for r in rows])
            cols = [spread([r[m]["catch_rate@calibrated"] for r in rows if m in r and r[m].get("failures")])
                    for m in ("drop", "bump")]
            print(f"| {label} | {job.replace('-v1', '')} | {fa} | {cols[0]} | {cols[1]} |")


if __name__ == "__main__":
    print(f"Seeds: {', '.join(sorted(R, key=int))}. Each cell is the mean over seeds, with the lowest and highest seed in brackets.")
    print("\n## Alarm after 30 ms above threshold (the spec's rule)")
    table(None)
    print("\n## Alarm after 100 ms above threshold")
    table("persist_10_rows")
