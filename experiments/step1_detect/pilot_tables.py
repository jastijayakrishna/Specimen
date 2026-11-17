"""Print the pilot's result tables as markdown, from experiments/step1_detect/results/pilot/pilot.json."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

R = json.loads(Path("experiments/step1_detect/results/pilot/pilot.json").read_text())
JOBS = ["PickCube-v1", "PushCube-v1", "StackCube-v1"]
LABELS = {
    "physics_checks": "Physics checks",
    "catch": "Catch, as specified",
    "catch_job_expect": "Catch, job's own expectation",
    "catch_job_expect_hand_force_only": "same, hand force only (no joint torques)",
    "catch_job_expect_gripper_only": "same, gripper signals only",
    "catch_job_expect_with_fingertips": "same, plus fingertip sensor",
    "catch_job_expect_plus_physics": "Catch (own expectation) + physics checks",
    "catch_plus_physics": "Catch (as specified) + physics checks",
    "catch_seen_job": "Catch, trained on all three jobs",
    "catch_gripper_only": "Catch as specified, gripper signals only",
    "catch_with_fingertips": "Catch as specified, plus fingertip sensor",
}
ORDER = list(LABELS)


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def sec(x):
    return "–" if x is None else f"{x:+.2f} s"


def cell(d, mishap, point="calibrated"):
    m = d.get(mishap)
    if not m or not m.get("failures"):
        return "–"
    lo, hi = m[f"catch_ci@{point}"]
    return f"{pct(m[f'catch_rate@{point}'])} ({100 * lo:.0f}–{100 * hi:.0f})"


def table_per_job(k):
    for job in JOBS:
        fold = R[str(k)][job]
        print(f"\n**{job}** (left out of training)\n")
        print("| Detector | False alarms | Drops caught in time | Bump failures caught in time | Reaction (drop) | Names right (drop / bump) |")
        print("|---|---|---|---|---|---|")
        for name in ORDER:
            if name not in fold:
                continue
            d = fold[name]
            react = sec(d.get("drop", {}).get("median_reaction_s@calibrated")) if d.get("drop", {}).get("failures") else "–"
            names = " / ".join(pct(d.get(m, {}).get("naming_accuracy")) for m in ("drop", "bump"))
            print(f"| {LABELS[name]} | {pct(d['false_alarm_rate@calibrated'])} | {cell(d, 'drop')} | {cell(d, 'bump')} | {react} | {names} |")


def table_levels(mishap, point):
    names = ["physics_checks", "catch", "catch_job_expect", "catch_job_expect_hand_force_only", "catch_job_expect_plus_physics"]
    levels = sorted(R, key=int)
    print("\n| Detector | Job | " + " | ".join(f"level {k}" for k in levels) + " |")
    print("|---|---|" + "---|" * len(levels))
    for name in names:
        for job in JOBS:
            cells = []
            for k in levels:
                d = R[k][job].get(name, {})
                m = d.get(mishap)
                cells.append(pct(m[f"catch_rate@{point}"]) if m and m.get("failures") else "–")
            if any(c != "–" for c in cells):
                print(f"| {LABELS[name]} | {job.replace('-v1', '')} | " + " | ".join(cells) + " |")


def table_false_alarms():
    names = ["physics_checks", "catch", "catch_job_expect", "catch_job_expect_hand_force_only", "catch_job_expect_plus_physics"]
    levels = sorted(R, key=int)
    print("\n| Detector | Job | " + " | ".join(f"level {k}" for k in levels) + " |")
    print("|---|---|" + "---|" * len(levels))
    for name in names:
        for job in JOBS:
            cells = [pct(R[k][job][name]["false_alarm_rate@calibrated"]) if name in R[k][job] else "–" for k in levels]
            print(f"| {LABELS[name]} | {job.replace('-v1', '')} | " + " | ".join(cells) + " |")


def table_states():
    levels = sorted(R, key=int)
    print("\n| Feel network | Job | " + " | ".join(f"level {k}" for k in levels) + " |")
    print("|---|---|" + "---|" * len(levels))
    for name in ("catch", "catch_job_expect_hand_force_only", "catch_gripper_only", "catch_with_fingertips", "catch_seen_job"):
        for job in JOBS:
            cells = []
            for k in levels:
                cs = R[k][job].get(name, {}).get("contact_state")
                cells.append(f"{100 * cs['balanced_accuracy']:.0f}%" if cs else "–")
            if any(c != "–" for c in cells):
                print(f"| {LABELS.get(name, name)} | {job.replace('-v1', '')} | " + " | ".join(cells) + " |")


def counts():
    print("\n| Job | Clean test runs | Drops applied → failed | Bumps applied → failed | Bump failure kinds |")
    print("|---|---|---|---|---|")
    for job in JOBS:
        d = R["0"][job]["physics_checks"]
        drop, bump = d.get("drop"), d.get("bump")
        kinds = ", ".join(f"{v} {k}" for k, v in (bump or {}).get("onset_kinds", {}).items())
        print(f"| {job} | {d['clean_runs']} | " + (f"{drop['mishap_applied']} → {drop['failures']}" if drop else "no grasp") +
              f" | {bump['mishap_applied']} → {bump['failures']} | {kinds} |")


if __name__ == "__main__":
    print("## Episodes"); counts()
    print("\n## Nominal error level (1), thresholds from 40 successful runs"); table_per_job(1)
    print("\n## Drops caught in time, by error level (calibrated thresholds)"); table_levels("drop", "calibrated")
    print("\n## Bump failures caught in time, by error level (calibrated thresholds)"); table_levels("bump", "calibrated")
    print("\n## False alarms on successful runs, by error level (calibrated thresholds)"); table_false_alarms()
    print("\n## Drops caught in time at exactly 5% false alarms on the test runs"); table_levels("drop", "five_percent_on_test")
    print("\n## Bump failures caught in time at exactly 5% false alarms on the test runs"); table_levels("bump", "five_percent_on_test")
    print("\n## How well the feel network reads the true contact state (balanced accuracy)"); table_states()
