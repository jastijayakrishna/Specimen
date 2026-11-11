"""Print the best-variant study as markdown, from experiments/step1_detect/results/pilot/best.json."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
R = json.loads(Path("experiments/step1_detect/results/pilot/best.json").read_text())
JOBS = ["PickCube-v1", "PushCube-v1", "StackCube-v1"]
NAMES = {"physics_checks": "Physics checks", "catch_job_expect_gripper_only": "Catch, own expectation, gripper only",
         "catch_job_expect_gripper_only_plus_physics": "Both fused"}


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


print("| Run | Job | Detector | False alarms | Drops caught | Bump failures caught | Reaction (drop) |")
print("|---|---|---|---|---|---|---|")
for run in R:
    for job in JOBS:
        for name, label in NAMES.items():
            d = R[run][job].get(name)
            if d is None:
                continue
            cells = [pct(d[m]["catch_rate@calibrated"]) if m in d and d[m].get("failures") else "–" for m in ("drop", "bump")]
            react = d.get("drop", {}).get("median_reaction_s@calibrated")
            print(f"| {run.replace('_', ', ').replace('level', 'level ').replace('seed', 'seed ')} | {job.replace('-v1', '')} | {label} | "
                  f"{pct(d['false_alarm_rate@calibrated'])} | {cells[0]} | {cells[1]} | {'–' if react is None else f'{react:+.2f} s'} |")
