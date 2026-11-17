"""Feasibility pilot, part 2: train and score detectors on demo replays (amendment A4).

For each practice job in turn, detectors are built from the other two jobs' successful
replays, thresholds come from 40 successful replays of the left-out job, and the test is
that job's clean, drop and bump replays. Not a Phase 1 result: replays are open-loop and
this is the CPU simulator.

Run: uv run python -m experiments.step1_detect.pilot_eval     (writes experiments/step1_detect/results/pilot/pilot.json)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from catch.calibrate import conformal_threshold
from catch.detectors.catch_net import CatchDetector
from catch.detectors.physics_checks import PhysicsChecks
from catch.score import PERSIST_ROWS, first_alarm, held_score, in_time, proportion_ci
from catch.sense.errors import sense
from catch.sense.model import model_for_job
from catch.truth import STATE_NAMES, contact_state
from catch.world import CONTACT_N, JOBS, PRACTICE, SIM_HZ, seed

DATA, OUT = Path("data/pilot"), Path("experiments/step1_detect/results/pilot")
LEVELS = (0, 1, 2, 4)
# Fixed split of demo indices, so no demo is used in two sets.
SETS = {"train": range(0, 200), "calib": range(200, 240), "clean": range(240, 340),
        "drop": range(340, 440), "bump": range(440, 540)}
_cache = {}


def episodes(job, name, k):
    """[(raw episode, sensed signals at error level k, true contact state)] for one set."""
    key = (job, name, k)
    if key not in _cache:
        model, out = model_for_job(job), []
        for i in SETS[name]:
            path = DATA / job / f"{name}_{i}.npz"
            if not path.exists():
                continue
            e = dict(np.load(path))
            s = sense(e, model, k, np.random.default_rng(seed("pilot", job, i) + 1000 * k + 7))
            out.append((e, s, contact_state(e["robot_contact_n"], e["grasp"], e["obj_contact_n"])))
        _cache[key] = out
    return _cache[key]


def reach_deadline(job, k):
    """Row by which 90% of the job's successful runs have first touched something (truth, grading only)."""
    firsts = [int(np.argmax(e["robot_contact_n"] >= CONTACT_N)) for e, _, _ in episodes(job, "train", k)
              if (e["robot_contact_n"] >= CONTACT_N).any()]
    return int(np.quantile(firsts, 0.9))


def onset(job, name, e, k):
    """(row, kind): when the trouble starts in a failed mishap episode (spec section 7, simplified)."""
    row = int(e["mishap_row"])
    if name == "drop":
        return row, "drop"
    touch = np.flatnonzero(e["robot_contact_n"][row:] >= CONTACT_N)
    first_touch = row + int(touch[0]) if len(touch) else None
    if JOBS[job].grasp:
        closing = np.flatnonzero(e["target"][row:, 7] < 0.0)
        close_row = row + int(closing[0]) if len(closing) else len(e["q"]) - 1
        if first_touch is not None and first_touch < close_row:
            return first_touch, "contact"
        return close_row, "missed grasp"
    deadline = reach_deadline(job, k)
    if first_touch is not None and first_touch <= deadline:
        return first_touch, "contact"
    return max(deadline, row), "never reached"


RIGHT_NAMES = {"drop": {"drop"}, "missed grasp": {"missed grasp"},
               "contact": {"unexpected contact", "hit something while carrying", "bump"},
               "never reached": {"lost contact"}}


def evaluate(job, k, score_fn, name_fn, thresholds, rows=PERSIST_ROWS):
    """Score one detector on the left-out job's test sets. thresholds: {"calibrated": x}.

    rows: how many 10 ms rows the score must stay above the threshold for an alarm.
    """
    clean = [(e, s) for e, s, _ in episodes(job, "clean", k) if e["success"][-1]]
    clean_scores = [score_fn(s) for _, s in clean]
    clean_max = np.array([held_score(sc, rows).max() for sc in clean_scores])
    thr = dict(thresholds)
    thr["five_percent_on_test"] = float(np.quantile(clean_max, 0.95))    # the spec's main number
    out = {"clean_runs": len(clean)}
    for point, t in thr.items():
        out[f"false_alarm_rate@{point}"] = float(np.mean(clean_max > t))
    for name in ("drop", "bump"):
        runs = episodes(job, name, k)
        if not runs:
            continue
        applied = [(e, s) for e, s, _ in runs if e["mishap_applied"]]
        failed = [(e, s) for e, s in applied if not e["success"][-1]]
        res = {"mishap_applied": len(applied), "failures": len(failed), "recovered": len(applied) - len(failed)}
        if name == "drop" and applied:
            # A drop is felt the moment it happens, so it is also scored as an event: was it noticed within
            # 0.5 s, whether or not the robot then recovered? (A reacting policy often picks the object up again.)
            starts = [int(e["mishap_row"]) for e, _ in applied]
            for point, t in thr.items():
                alarms = [first_alarm(score_fn(s), t, rows) for _, s in applied]
                noticed = np.array([in_time(a, m, m) for a, m in zip(alarms, starts)], dtype=float)
                res[f"noticed_rate@{point}"] = float(noticed.mean())
                res[f"noticed_ci@{point}"] = proportion_ci(noticed)
                res[f"alarms_before_drop@{point}"] = int(sum(a is not None and a < m for a, m in zip(alarms, starts)))
        if failed:
            onsets = [onset(job, name, e, k) for e, _ in failed]
            scores = [score_fn(s) for _, s in failed]
            for point, t in thr.items():
                alarms = [first_alarm(sc, t, rows) for sc in scores]
                starts = [int(e["mishap_row"]) for e, _ in failed]
                caught = np.array([in_time(a, o[0], m) for a, o, m in zip(alarms, onsets, starts)], dtype=float)
                res[f"alarms_before_mishap@{point}"] = int(sum(a is not None and a < m for a, m in zip(alarms, starts)))
                react = [(a - o[0]) / SIM_HZ for a, o, c in zip(alarms, onsets, caught) if c]
                res[f"catch_rate@{point}"] = float(caught.mean())
                res[f"catch_ci@{point}"] = proportion_ci(caught)
                res[f"median_reaction_s@{point}"] = float(np.median(react)) if react else None
                if point == "calibrated" and name_fn is not None:
                    named = [name_fn(s, a) in RIGHT_NAMES[o[1]] for (e, s), a, o, c in
                             zip(failed, alarms, onsets, caught) if c]
                    res["naming_accuracy"] = float(np.mean(named)) if named else None
            res["onset_kinds"] = {kind: int(sum(o[1] == kind for o in onsets)) for kind in sorted({o[1] for o in onsets})}
        out[name] = res
    return out


def state_accuracy(det, job, k):
    """How well network F reads the true contact state on the left-out job's clean test runs."""
    truth, pred = [], []
    for _, s, st in episodes(job, "clean", k):
        truth.append(st[30:])
        pred.append(det.probs(s)[0].argmax(axis=1)[30:])
    truth, pred = np.concatenate(truth), np.concatenate(pred)
    recall = {STATE_NAMES[c]: float((pred[truth == c] == c).mean()) for c in range(4) if (truth == c).any()}
    return {"accuracy": float((pred == truth).mean()), "recall_by_state": recall,
            "balanced_accuracy": float(np.mean(list(recall.values())))}


def calibrated(job, k, score_fn, alpha=0.05, rows=PERSIST_ROWS):
    maxima = [held_score(score_fn(s), rows).max() for e, s, _ in episodes(job, "calib", k) if e["success"][-1]]
    return conformal_threshold(maxima, alpha)


# Detector variants. "job_expect": the expectation network learns from 50 successful runs of
# the left-out job itself (no truth labels, no failures); feeling still comes from the other jobs.
VARIANTS = {
    "catch": {},
    "catch_seen_job": {"train_all": True},
    "catch_gripper_only": {"use_arm": False},
    "catch_with_fingertips": {"use_tips": True},
    "catch_job_expect": {"job_expect": True},
    "catch_job_expect_hand_force_only": {"job_expect": True, "use_torque": False},
    "catch_job_expect_gripper_only": {"job_expect": True, "use_arm": False},
    "catch_job_expect_with_fingertips": {"job_expect": True, "use_tips": True},
    "physics_checks": {},
}
EVERY_LEVEL = ["catch", "catch_job_expect", "catch_job_expect_hand_force_only", "physics_checks"]
EXPECT_RUNS = 50


def run_fold(job, k, variants, seed=0, also_rows=None):
    others = [j for j in PRACTICE if j != job]
    result, dets, felt_nets = {}, {}, {}
    for variant in variants:
        t0, opt = time.time(), VARIANTS[variant]
        train_jobs = PRACTICE if opt.get("train_all") else others
        train = [(s, st) for j in train_jobs for e, s, st in episodes(j, "train", k)]
        if variant == "physics_checks":
            det, entry = PhysicsChecks().fit([s for s, _ in train]), {}
        else:
            det = CatchDetector(use_arm=opt.get("use_arm", True), use_tips=opt.get("use_tips", False),
                                use_torque=opt.get("use_torque", True), seed=seed)
            own = [s for e, s, _ in episodes(job, "train", k)[:EXPECT_RUNS]] if opt.get("job_expect") else None
            key = (opt.get("use_arm", True), opt.get("use_tips", False), opt.get("use_torque", True), bool(opt.get("train_all")))
            det.fit(train, expect_runs=own, felt_net=felt_nets.get(key))      # variants with the same F share it
            felt_nets[key] = det.F
            entry = {"contact_state": state_accuracy(det, job, k)}
        entry.update(evaluate(job, k, det.score, det.name, {"calibrated": calibrated(job, k, det.score)}))
        if also_rows:       # the same detector with a longer persistence rule
            thr = {"calibrated": calibrated(job, k, det.score, rows=also_rows)}
            entry[f"persist_{also_rows}_rows"] = evaluate(job, k, det.score, None, thr, rows=also_rows)
        result[variant], dets[variant] = entry, det
        print(f"  {job} k={k} {variant}: {time.time() - t0:.0f} s", flush=True)
    for a_name in ("catch", "catch_job_expect", "catch_job_expect_gripper_only"):
        if a_name in dets and "physics_checks" in dets:
            a, b = dets[a_name], dets["physics_checks"]
            ta, tb = calibrated(job, k, a.score, 0.025), calibrated(job, k, b.score, 0.025)   # half the budget each

            def fused(s, a=a, b=b, ta=ta, tb=tb):
                return np.maximum(a.score(s) / ta, b.score(s) / tb)
            result[f"{a_name}_plus_physics"] = evaluate(job, k, fused, None, {"calibrated": 1.0})
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    levels = [int(a) for a in sys.argv[1:]] or LEVELS
    path = OUT / "pilot.json"
    for k in levels:
        variants = list(VARIANTS) if k == 1 else EVERY_LEVEL
        for job in PRACTICE:
            fold = run_fold(job, k, variants)
            results = json.loads(path.read_text()) if path.exists() else {}
            results.setdefault(str(k), {}).setdefault(job, {}).update(fold)
            path.write_text(json.dumps(results, indent=1))
        _cache.clear()
    print("wrote", path)


if __name__ == "__main__":
    main()
