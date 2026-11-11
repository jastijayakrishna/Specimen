"""Feasibility pilot, part 4: the stable Catch variant, alone and fused with the physics checks.

Gripper-only Catch with the job's own expectation, at every error level (seed 0) and
with three seeds at level 1. Run: uv run python -m experiments.step1_detect.pilot_best  (writes experiments/step1_detect/results/pilot/best.json)
"""
import json

from experiments.step1_detect import pilot_eval as pe

VARIANTS = ["catch_job_expect_gripper_only", "physics_checks"]
RUNS = [(0, 0), (1, 0), (2, 0), (4, 0), (1, 1), (1, 2)]       # (error level, seed)


def main():
    path = pe.OUT / "best.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for k, seed in RUNS:
        key = f"level{k}_seed{seed}"
        for job in pe.PRACTICE:
            if job in out.get(key, {}):
                continue
            out.setdefault(key, {})[job] = pe.run_fold(job, k, VARIANTS, seed=seed)
            path.write_text(json.dumps(out, indent=1))
        pe._cache.clear()
    print("wrote", path)


if __name__ == "__main__":
    main()
