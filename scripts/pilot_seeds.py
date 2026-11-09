"""Feasibility pilot, part 3: how much do results move with the training seed and the persistence rule? (error level 1)

Run: uv run python scripts/pilot_seeds.py     (writes results/pilot/seeds.json)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pilot_eval as pe  # noqa: E402

VARIANTS = ["catch", "catch_job_expect", "catch_job_expect_gripper_only", "catch_job_expect_with_fingertips",
            "physics_checks"]
SEEDS = (0, 1, 2, 3, 4)
LONG_RULE_ROWS = 10      # also score a 100 ms persistence rule next to the spec's 30 ms


def main():
    path = pe.OUT / "seeds.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for seed in SEEDS:
        for job in pe.PRACTICE:
            if job in out.get(str(seed), {}):
                continue
            out.setdefault(str(seed), {})[job] = pe.run_fold(job, 1, VARIANTS, seed=seed, also_rows=LONG_RULE_ROWS)
            path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
