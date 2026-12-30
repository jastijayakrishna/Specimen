"""See it in about two minutes: a G1 or H1 wears out, reads its own wear from walking, and is pushed with and without its correction.

One robot from the everyday test: realistic motors, a load it is not told about, pushes from soft to hard. Every seed is another robot and
none is from the experiments. One robot proves nothing; the results over many are in report/results.md.

    python -m robot.demo --robot g1 --seed 1
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import ageing_everyday as el
from robot import ageing_motors as am
from robot import ageing_stronger as sc
from robot import simulated
from robot.checkpoint import read_trials, start_worker

BASE = 950_000_000                                  # + 1,000,000 per seed: unused by every experiment


def run(robot: str, seed: int, pushes: int, workers: int) -> None:
    torque, base, share = simulated.quiet_torques(robot), BASE + 1_000_000 * seed, read_trials(sc.TRIALS)[robot]["share"]
    body = ag.life(np.random.default_rng([base, 1]), robot, torque, base)
    new, worn = (el.day(robot, base, 0, body, torque, 1, a) for a in (0.0, 1.0))
    hard = np.random.default_rng([base, 99]).uniform(*el.PUSH, pushes)

    def push(condition: dict[str, Any], z: Any) -> Any:
        return pool.map(ag.pushed, [(robot, condition | {"push": float(p)}, z, True, base + 10_000 + i) for i, p in enumerate(hard)])

    with ProcessPoolExecutor(workers, initializer=start_worker) as pool:
        print(f"This {robot.upper()} wears out over its design life and reads itself at every quarter of it. This takes about two minutes.", flush=True)
        read = pool.submit(el.lived, (robot, base, 0, body, torque, "stronger", share))
        fresh, alone = push(new, None), push(worn, None)
        loss, friction = next((x["loss"], x["friction"]) for x in read.result() if x["age"] == 1.0)
        print(f"\n{'':28}{'lost strength':^17}{'added friction (N m)':^24}\n{'joint':28}{'true':>8}{'read':>8} {'true':>12}{'read':>8}")
        for j, name in enumerate(simulated.damaged(robot, {}).model.joint(1 + j).name for j in range(len(torque))):
            print(f"{name:28}{body['wear']['strength'][j]:8.0%}{loss[j]:8.0%} {body['wear']['friction'][j] * torque[j]:12.1f}{friction[j]:8.1f}")
        helped = push(worn, am.correction("stronger", loss, friction, share, torque))
        print(f"\nFalls in the same {pushes} pushes")
        for what, runs in (("new", fresh), ("worn", alone), ("worn, correcting itself", helped)):
            print(f"  {what:26}{sum(fell for fell, _ in runs):3}", flush=True)
    print("\nThis is one simulated robot. Results over many, and where the method loses: report/results.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=("g1", "h1"), default="g1")
    parser.add_argument("--seed", type=int, default=1, help="another robot")
    parser.add_argument("--pushes", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.robot, args.seed, args.pushes, args.workers)
