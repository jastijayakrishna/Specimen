"""Closed-loop pilot, part 1: record a reacting policy on one job, with and without mishaps. CPU simulator.

  uv run python -m experiments.step1_detect.policy_record PickCube-v1                          # the PPO policy ManiSkill ships
  python -m experiments.step1_detect.policy_record PickCube-v1 --policy camera --ckpt policy.pt --maniskill /content/ManiSkill

Writes <out>/<set>_<i>.npz, skips files that already exist, and writes <out>/summary.json at the end.
The clean, drop and bump sets start from the same seeds, so each mishap run has a clean twin.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from catch.policy import load_ppo_actor, make_policy_env, rollout
from catch.record import Recorder, save_run
from catch.stress.mishaps import Bump, Drop
from catch.thermal import ThermalGuard
from catch.world import JOBS, seed

PPO_LIMIT = 100   # control steps: twice the length of the PPO policy's own demos (spec 4.1)
# set name: (seed range it draws from, episodes)
SETS = {"gate": ("gate", 100), "train": ("det_train", 100), "calib": ("calib", 100),
        "clean": ("practice", 300), "drop": ("practice", 300), "bump": ("practice", 300),
        "holdout": ("false_alarms", 2000)}     # normal runs only, for experiments/step1_detect/policy_false_alarms.py; not a default set
DEFAULT_SETS = {"ppo": "train,calib,clean,drop,bump", "camera": "gate,train,calib,clean,drop,bump"}
MISHAPS = {"drop": Drop, "bump": Bump}


def summarize(out: Path) -> dict:
    res = {}
    for path in sorted(out.glob("*.npz")):
        name = path.stem.rsplit("_", 1)[0]
        e = np.load(path)
        entry = res.setdefault(name, {"episodes": 0, "succeeded": 0, "mishap_landed": 0, "succeeded_after_mishap": 0})
        entry["episodes"] += 1
        entry["succeeded"] += int(bool(e["ok"]))
        if "mishap_applied" in e and bool(e["mishap_applied"]):
            entry["mishap_landed"] += 1
            entry["succeeded_after_mishap"] += int(bool(e["ok"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--policy", choices=("ppo", "camera"), default="ppo")
    ap.add_argument("--ckpt", help="camera: trained weights from experiments/step1_detect/train_policy.py")
    ap.add_argument("--maniskill", default=str(Path.home() / "work" / "ManiSkill"), help="camera: ManiSkill source at the pinned commit")
    ap.add_argument("--step0", default="experiments/step1_detect/results/check_demos.json", help="camera: control mode and time limit")
    ap.add_argument("--out", default=None, help="default: data/policy/<job> (ppo) or data/camera/<job> (camera)")
    ap.add_argument("--sets", default=None, help="comma-separated; default depends on the policy")
    ap.add_argument("--count", type=int, default=None, help="episodes per set, instead of the full counts")
    ap.add_argument("--laptop", action="store_true", help="camera policy: pause when the GPU gets close to its 87 C limit")
    args = ap.parse_args()

    job = args.job
    out = Path(args.out or f"data/{'policy' if args.policy == 'ppo' else 'camera'}/{job}")
    out.mkdir(parents=True, exist_ok=True)
    todo = []                                                   # (set name, seed, file) still to record
    for name in (args.sets or DEFAULT_SETS[args.policy]).split(","):
        use, count = SETS[name]
        if name == "drop" and not JOBS[job].grasp:
            continue
        todo += [(name, seed(use, job, i), out / f"{name}_{i}.npz") for i in range(args.count or count)]
    todo = [t for t in todo if not t[2].exists()]
    if not todo:
        print(f"{job}: finished, 0 new episodes in 0 s")
        print(json.dumps(summarize(out)), flush=True)
        return

    if args.policy == "ppo":
        env, policy, limit = make_policy_env(job), load_ppo_actor(job), PPO_LIMIT
    else:
        from catch.camera_policy import CameraPolicy
        from catch.laptop import setup_rendering
        setup_rendering()
        step0 = json.loads(Path(args.step0).read_text())[job]
        policy = CameraPolicy(job, step0["control_mode"], args.ckpt, args.maniskill)
        env, limit = policy.env, step0["time_limit_steps"]
    rec = Recorder(env)
    # Only GPU work is guarded: asking an idle GPU for its temperature wakes it, and it then draws about 20 W.
    guard = ThermalGuard(target=84.0, pause_at=86.0, resume_at=82.0) if args.laptop and args.policy == "camera" else None
    t0, done = time.time(), 0
    for name, s, path in todo:
        if guard:
            guard.wait()
        mishap = MISHAPS[name](np.random.default_rng(s + 1)) if name in MISHAPS else None
        e = rollout(env, rec, policy, s, limit, mishap=mishap)
        save_run(path, e)
        done += 1
        if done % 50 == 0:
            print(f"{job} {path.stem}: {done} of {len(todo)} episodes, {time.time() - t0:.0f} s", flush=True)
    env.close()
    summary = summarize(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{job}: finished, {done} new episodes in {time.time() - t0:.0f} s")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
