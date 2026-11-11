"""Phase 4: the closed-loop pilot of results/policy/REPORT.md again, on MuJoCo instead of PhysX.

scripts/policy_record.py records the same sets from the same seeds and scripts/policy_eval.py scores them;
only the world they run in is swapped. The feel network and the physics checks still come from PhysX
replays (data/pilot), the expectation and the thresholds from MuJoCo's own successful runs.

Run from the repo root: .venv/Scripts/python.exe phase4/run.py
Writes data/phase4/PickCube-v1/ and phase4/results/PickCube-v1.json, then prints the tables. CPU only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import policy_eval
import policy_record
import policy_tables
from mujoco_world import JOB, MujocoWorld

DATA, OUT = Path("data/phase4") / JOB, Path("phase4/results")

if __name__ == "__main__":
    policy_record.make_policy_env = lambda job: MujocoWorld()
    policy_record.Recorder = lambda env: env              # the MuJoCo world records itself
    sys.argv[1:] = [JOB, "--out", str(DATA)]
    policy_record.main()
    policy_eval.main(JOB, DATA, OUT)
    policy_tables.main(JOB, OUT)
