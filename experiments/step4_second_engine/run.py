"""Phase 4: the closed-loop pilot of experiments/step1_detect/results/policy/REPORT.md again, on MuJoCo instead of PhysX.

experiments/step1_detect/policy_record.py records the same sets from the same seeds and experiments/step1_detect/policy_eval.py scores them;
only the world they run in is swapped. The feel network and the physics checks still come from PhysX
replays (data/pilot), the expectation and the thresholds from MuJoCo's own successful runs.

Run from the repo root: .venv/Scripts/python.exe -m experiments.step4_second_engine.run
Writes data/phase4/PickCube-v1/ and experiments/step4_second_engine/results/PickCube-v1.json, then prints the tables. CPU only.
"""
import sys
from pathlib import Path

from experiments.step1_detect import policy_eval, policy_record, policy_tables
from experiments.step4_second_engine.mujoco_world import JOB, MujocoWorld

DATA, OUT = Path("data/phase4") / JOB, Path("experiments/step4_second_engine/results")

if __name__ == "__main__":
    policy_record.make_policy_env = lambda job: MujocoWorld()
    policy_record.Recorder = lambda env: env              # the MuJoCo world records itself
    sys.argv[1:] = [JOB, "--out", str(DATA)]
    policy_record.main()
    policy_eval.main(JOB, DATA, OUT)
    policy_tables.main(JOB, OUT)
