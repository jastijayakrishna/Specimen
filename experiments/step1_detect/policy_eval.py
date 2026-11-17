"""Closed-loop pilot, part 2: score the detectors on a reacting policy's runs.

As in the replay pilot, the feel network and the physics checks are built from the other two practice
jobs' demo replays (data/pilot). From this job the detectors get only what a deployment would have:
successful runs of its own policy, for the expectation network and for the thresholds. The test is the
policy's clean, drop and bump runs (data/policy, from experiments/step1_detect/policy_record.py).

Run: uv run python -m experiments.step1_detect.policy_eval PickCube-v1        (writes experiments/step1_detect/results/policy/<job>.json)
     uv run python -m experiments.step1_detect.policy_eval PickCube-v1 --data experiments/step1_detect/results/colab/camera_pilot/episodes/PickCube-v1-d50 --out experiments/step1_detect/results/camera
"""
import argparse
import json
from pathlib import Path

import numpy as np

from catch.sense.errors import sense
from catch.sense.model import model_for_job
from catch.truth import contact_state
from experiments.step1_detect import pilot_eval as pe

SET_NAMES = ("train", "calib", "clean", "drop", "bump")
VARIANTS = ["physics_checks", "catch", "catch_job_expect", "catch_job_expect_gripper_only"]
RUNS = [(1, 0), (1, 1), (1, 2), (0, 0), (2, 0), (4, 0)]          # (error level, training seed)


def load(job, k, data: Path):
    """Put the policy's runs where pilot_eval looks for the left-out job's sets."""
    model = model_for_job(job)
    for n, name in enumerate(SET_NAMES):
        runs = []
        paths = sorted(data.glob(f"{name}_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
        for path in paths:
            e = dict(np.load(path))
            e["success"] = np.append(e["success"][:-1], bool(e["ok"]))     # a run succeeded if success held for 1 s
            if name == "train" and not e["ok"]:
                continue                                                   # the expectation learns from successes only
            s = sense(e, model, k, np.random.default_rng(int(e["seed"]) + 1000 * k + 7 + n))
            runs.append((e, s, contact_state(e["robot_contact_n"], e["grasp"], e["obj_contact_n"])))
        pe._cache[(job, name, k)] = runs


def policy_summary(job, k):
    """What the policy itself does: success when nothing goes wrong, and what each mishap costs it."""
    out = {}
    for name in ("clean", "drop", "bump"):
        runs = [e for e, _, _ in pe._cache[(job, name, k)]]
        applied = [e for e in runs if name == "clean" or e["mishap_applied"]]
        out[name] = {"episodes": len(runs), "counted": len(applied),
                     "succeeded": int(sum(bool(e["ok"]) for e in applied)),
                     "mean_seconds": float(np.mean([int(e["steps"]) for e in applied]) / 20) if applied else None}
    return out


def main(job, data: Path, out: Path, runs=RUNS):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{job}.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for k, seed in runs:
        load(job, k, data)
        results["policy"] = policy_summary(job, k)
        fold = pe.run_fold(job, k, VARIANTS, seed=seed)
        results.setdefault(f"level_{k}", {})[f"seed_{seed}"] = fold
        path.write_text(json.dumps(results, indent=1))
        pe._cache.clear()
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--data", default=None, help="folder of recorded runs; default data/policy/<job>")
    ap.add_argument("--out", default="experiments/step1_detect/results/policy")
    args = ap.parse_args()
    main(args.job, Path(args.data or f"data/policy/{args.job}"), Path(args.out))
