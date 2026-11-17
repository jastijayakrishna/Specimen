"""Is a failed run still fixable when the alarm comes? An offline look at the closed-loop pilot's runs.

Nothing here recovers anything. "Retry possible" is a geometric stand-in for it: the cube rests at its
starting height, is not held, and lies within 0.15 m of the origin in x and y (PickCube places cubes within
0.10 m, and the largest bump adds 0.05 m). Detectors are built as in pilot_eval.run_fold, error level 1.

Run: uv run python -m experiments.step1_detect.policy_actionable PickCube-v1     (writes experiments/step1_detect/results/policy/actionable.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

from catch.detectors.catch_net import CatchDetector
from catch.detectors.physics_checks import PhysicsChecks
from catch.score import IN_TIME_ROWS, first_alarm, held_score, in_time
from catch.world import PRACTICE, SIM_HZ
from experiments.step1_detect import pilot_eval as pe, policy_eval

K, SEEDS, REACH_M, ON_TABLE_M, LIMIT_ROWS = 1, (0, 1, 2), 0.15, 0.005, 500


def detectors(job, seed):
    """{name: (score function, threshold)}"""
    train = [(s, st) for j in PRACTICE if j != job for e, s, st in pe.episodes(j, "train", K)]
    own = [s for e, s, _ in pe.episodes(job, "train", K)[:pe.EXPECT_RUNS]]
    physics = PhysicsChecks().fit([s for s, _ in train])
    grip = CatchDetector(use_arm=False, seed=seed).fit(train, expect_runs=own)
    ta, tb = pe.calibrated(job, K, grip.score, 0.025), pe.calibrated(job, K, physics.score, 0.025)
    return {"physics checks": (physics.score, pe.calibrated(job, K, physics.score)),
            "Catch, gripper signals only": (grip.score, pe.calibrated(job, K, grip.score)),
            "fused": (lambda s: np.maximum(grip.score(s) / ta, physics.score(s) / tb), 1.0)}


def alarm_after(score, threshold, start):
    above = np.flatnonzero(held_score(score)[start:] > threshold)
    return start + int(above[0]) if len(above) else None


def retry_possible(e, row):
    row = min(row, len(e["q"]) - 1)
    pose, start = e["obj_pose"][row, 0], e["obj_pose"][0, 0]
    return bool(abs(pose[2] - start[2]) < ON_TABLE_M and np.abs(pose[:2]).max() <= REACH_M and not e["grasp"][row, 0])


def median(values):
    return round(float(np.median(values)), 2)


def bumps(job, dets):
    failed = [(e, s) for e, s, _ in pe.episodes(job, "bump", K) if e["mishap_applied"] and not e["success"][-1]]
    onsets = [pe.onset(job, "bump", e, K)[0] for e, _ in failed]
    moved = lambda e, row: float(np.linalg.norm(e["obj_pose"][min(row, len(e["q"]) - 1), 0, :2] - e["obj_pose"][0, 0, :2]))
    closed = [e["target"][o:, 7] < 0 for (e, _), o in zip(failed, onsets)]
    out = {"failures": len(failed),
           "retry_possible_when_the_trouble_starts": sum(retry_possible(e, o) for (e, _), o in zip(failed, onsets)),
           "retry_possible_at_the_end": sum(retry_possible(e, len(e["q"])) for e, _ in failed),
           "median_cube_distance_from_start_m": {label: median([moved(e, o + d) for (e, _), o in zip(failed, onsets)])
                                                 for label, d in (("when the trouble starts", 0), ("0.2 s later", 20), ("1 s later", 100), ("at the end", LIMIT_ROWS))},
           "runs_where_the_policy_reopened_and_closed_again": sum(int(c[0]) + int(np.sum(~c[:-1] & c[1:])) >= 2 for c in closed)}
    for name, (score, thr) in dets.items():
        n = {"caught_in_time": 0, "alarm_while_retry_possible": 0, "alarm_too_late_for_a_retry": 0, "no_alarm_after_the_bump": 0}
        left = []
        for (e, s), onset in zip(failed, onsets):
            sc, m = score(s), int(e["mishap_row"])
            n["caught_in_time"] += in_time(first_alarm(sc, thr), onset, m)
            alarm = alarm_after(sc, thr, m)
            if alarm is None:
                n["no_alarm_after_the_bump"] += 1
            else:
                n["alarm_while_retry_possible" if retry_possible(e, alarm) else "alarm_too_late_for_a_retry"] += 1
                left.append((LIMIT_ROWS - alarm) / SIM_HZ)
        out[name] = {**n, "median_seconds_left_after_the_alarm": median(left)}
    return out


def drops(job, dets):
    applied = [(e, s) for e, s, _ in pe.episodes(job, "drop", K) if e["mishap_applied"]]
    reopen = [int(e["mishap_row"]) + int(np.argmax(np.append(e["target"][int(e["mishap_row"]):, 7] >= 0, True))) for e, _ in applied]
    out = {"drops": len(applied), "recovered_by_the_policy": sum(bool(e["success"][-1]) for e, _ in applied),
           "median_s_until_the_policy_reopens": median([(r - int(e["mishap_row"])) / SIM_HZ for (e, _), r in zip(applied, reopen)])}
    for name, (score, thr) in dets.items():
        alarms = [alarm_after(score(s), thr, int(e["mishap_row"])) for e, s in applied]
        out[name] = {"alarm_within_0.5_s": sum(a is not None and a <= int(e["mishap_row"]) + IN_TIME_ROWS for a, (e, _) in zip(alarms, applied)),
                     "alarm_before_the_policy_reopens": sum(a is not None and a < r for a, r in zip(alarms, reopen))}
    return out


def main(job):
    policy_eval.load(job, K, Path("data/policy") / job)
    out = {"median_s_of_a_clean_run": median([int(e["steps"]) / 20 for e, _, _ in pe.episodes(job, "clean", K) if e["success"][-1]])}
    for seed in SEEDS:
        dets = detectors(job, seed)
        out[f"seed_{seed}"] = {"bump": bumps(job, dets), "drop": drops(job, dets)}
        Path("experiments/step1_detect/results/policy/actionable.json").write_text(json.dumps(out, indent=1))
        print(f"seed {seed}:", json.dumps(out[f"seed_{seed}"], indent=1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PickCube-v1")
