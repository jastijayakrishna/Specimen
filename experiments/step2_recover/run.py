"""The paired experiment: the same seeds and mishaps in every arm, with and without acting on an alarm. CPU simulator.

  python -m experiments.step2_recover.run PickCube-v1 --arm none|timer|home|lift [--sets clean,drop,bump] [--count N] [--first I]

Arms: none is the plain policy; timer has no detector and goes home at one fixed control step; home and lift
start that fix when the fused detector alarms. Writes data/phase2/<job>/<arm>/<set>_<i>.npz, skips files that exist.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from catch.policy import load_ppo_actor, make_policy_env, rollout
from catch.record import Recorder, save_run
from catch.sense.model import model_for_job
from catch.world import seed
from experiments.step1_detect.policy_record import MISHAPS
from experiments.step2_recover.monitor import Timer, build
from experiments.step2_recover.recover import Recover

LIMIT = 200                                                                 # control steps: 10 s
DATA = Path("data/phase2")
ARMS = {"none": None, "timer": "home", "home": "home", "lift": "lift"}      # arm: the fix its alarm starts


def setup(job):
    env = make_policy_env(job)
    return env, Recorder(env), load_ppo_actor(job)


def episode(env, rec, policy, job, set_name, i, monitor=None, choose=None, limit=LIMIT) -> dict:
    """Run i of one set. With a monitor, its first alarm starts the fix that choose(alarm row, failure name) names."""
    s = seed("practice", job, 1000 + i)                                     # nothing was fitted or chosen on these seeds
    mishap = MISHAPS[set_name](np.random.default_rng(s + 1)) if set_name in MISHAPS else None
    if monitor is None:
        return rollout(env, rec, policy, s, limit, mishap=mishap)
    policy = Recover(policy, monitor, choose, rec, model_for_job(job))
    e = rollout(env, rec, policy, s, limit, mishap=mishap)
    e.update(policy.log())
    return e


def timer_step(job):
    """The control step by which 99% of the policy's successful calibration runs had ended."""
    runs = [np.load(path) for path in Path("data/policy", job).glob("calib_*.npz")]
    return int(np.quantile([int(e["steps"]) for e in runs if e["ok"]], 0.99, method="inverted_cdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--sets", default="clean,drop,bump")
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--first", type=int, default=0)
    args = ap.parse_args()
    job, fix = args.job, ARMS[args.arm]
    out = DATA / job / args.arm
    out.mkdir(parents=True, exist_ok=True)
    todo = [(name, i, out / f"{name}_{i}.npz") for name in args.sets.split(",") for i in range(args.first, args.first + args.count)]
    todo = [t for t in todo if not t[2].exists()]
    monitor = None if fix is None else Timer(timer_step(job)) if args.arm == "timer" else build(job, LIMIT)
    env, rec, policy = setup(job)
    t0 = time.time()
    for done, (name, i, path) in enumerate(todo, 1):
        e = episode(env, rec, policy, job, name, i, monitor, lambda row, failure: fix)
        save_run(path, e)
        if done % 50 == 0:
            print(f"{job} {args.arm} {path.stem}: {done} of {len(todo)} runs, {time.time() - t0:.0f} s", flush=True)
    env.close()
    print(f"{job} {args.arm}: {len(todo)} new runs in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
