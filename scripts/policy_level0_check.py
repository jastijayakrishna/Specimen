"""Why does gripper-only Catch catch fewer bump failures with perfect sensors (level 0) than with noisy ones?

Prints, for error levels 0 and 1: the calibrated threshold, how the clean runs' top scores are spread, and
how high the score gets in the 0.5 s after trouble starts in the failed bump runs. A diagnosis only.

Run: uv run python scripts/policy_level0_check.py PickCube-v1
"""
import sys
from pathlib import Path

import numpy as np

import pilot_eval as pe
import policy_eval
from catch.detectors.catch_net import CatchDetector
from catch.score import IN_TIME_ROWS, PERSIST_ROWS, held_score
from catch.world import PRACTICE

sys.stdout.reconfigure(encoding="utf-8")


def main(job):
    for k in (0, 1):
        policy_eval.load(job, k, Path("data/policy") / job)
        train = [(s, st) for j in PRACTICE if j != job for e, s, st in pe.episodes(j, "train", k)]
        det = CatchDetector(use_arm=False, seed=0)
        det.fit(train, expect_runs=[s for e, s, _ in pe.episodes(job, "train", k)[:pe.EXPECT_RUNS]])
        top = lambda runs: np.array([held_score(det.score(s), PERSIST_ROWS).max() for e, s in runs])
        calib = top([(e, s) for e, s, _ in pe.episodes(job, "calib", k) if e["success"][-1]])
        clean = top([(e, s) for e, s, _ in pe.episodes(job, "clean", k) if e["success"][-1]])
        thr = pe.calibrated(job, k, det.score)
        failed = [(e, s) for e, s, _ in pe.episodes(job, "bump", k) if e["mishap_applied"] and not e["success"][-1]]
        window = []
        for e, s in failed:
            start = pe.onset(job, "bump", e)[0]
            window.append(held_score(det.score(s), PERSIST_ROWS)[int(e["mishap_row"]):start + IN_TIME_ROWS + 1].max())
        window = np.array(window)
        q = lambda x: np.quantile(x, [0.5, 0.9, 0.95, 0.99, 1.0]).round(2).tolist()
        print(f"level {k}: threshold {thr:.2f}")
        print(f"  calibration runs' top score, 50/90/95/99/100%: {q(calib)}")
        print(f"  clean test runs' top score,  50/90/95/99/100%: {q(clean)}  -> false alarms {np.mean(clean > thr):.3f}")
        print(f"  failed bump runs, top score in the in-time window, 10/25/50/75%: "
              f"{np.quantile(window, [0.1, 0.25, 0.5, 0.75]).round(2).tolist()}  -> caught {np.mean(window > thr):.2f}")
        pe._cache.clear()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PickCube-v1")
