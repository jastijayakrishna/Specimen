"""Why runs still fail when the robot acts on its alarm: every failed run of the fix arms, sorted by cause.

  python -m experiments.step2_recover.failures PickCube-v1

Each failed run gets the first cause that applies:
- no alarm: the detector never fired;
- the fix was spent before the mishap: a false alarm used up the run's one fix;
- object already out of reach at the alarm: the alarm came too late;
- object lost during the fix: in reach at the alarm, but when the fix ended no retry could work (the rule of
  experiments/step1_detect/policy_actionable.py);
- retry failed with the object in reach: the fix did its part and the policy failed again.
"""
import sys
from collections import Counter

import numpy as np

from experiments.step1_detect.policy_actionable import REACH_M, retry_possible
from experiments.step2_recover.report import SETS
from experiments.step2_recover.run import ARMS, DATA


def cause(e) -> str:
    if e["alarm_row"] < 0:
        return "no alarm"
    if "mishap_applied" in e and e["mishap_applied"] and e["alarm_row"] < e["mishap_row"]:
        return "the fix was spent before the mishap"
    if np.abs(e["obj_pose"][int(e["alarm_row"]), 0, :2]).max() > REACH_M:
        return "object already out of reach at the alarm"
    if not retry_possible(e, int(e["alarm_row"]) + 5 * int(e["fix_steps"])):
        return "object lost during the fix"
    return "retry failed with the object in reach"


def main(job):
    for arm in [a for a in ARMS if a != "none"]:
        for name in SETS:
            failed = [e for e in map(np.load, sorted((DATA / job / arm).glob(f"{name}_*.npz"))) if not e["ok"]]
            if failed:
                print(f"{arm} {name}: {len(failed)} failed:", dict(Counter(cause(e) for e in failed)))


if __name__ == "__main__":
    main(sys.argv[1])
