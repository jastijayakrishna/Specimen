"""A first detection test on REASSEMBLE: Catch's physics checks, with scales and a threshold per action.

For each of pick, insert, remove and place, the checks take their scales from the successful segments
of half the training recordings and their alarm threshold (5% false alarms) from the successful segments
of the other half. The test recordings' segments are then scored: failures should raise an alarm,
successes should not. Failed segments of the training recordings, which set neither scales nor
threshold, are scored as well. Two plain gripper signs are counted beside the alarms.
The dataset's own split says which recordings train and which test. NOTES.md lists what differs
from the simulated detector. Writes experiments/step6_real_robot/results/detection.json.

    .venv/Scripts/python.exe -m experiments.step6_real_robot.detect
"""
import json
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from catch.calibrate import conformal_threshold
from catch.detectors.physics_checks import PhysicsChecks, channels
from catch.score import first_alarm, held_score
from catch.sense.errors import FULLY_CLOSED_M, lag
from catch.sense.observer import hand_wrench
from catch.world import SIM_HZ
from experiments.step6_real_robot.fetch import DATA
from experiments.step6_real_robot.fr3 import fr3
from experiments.step6_real_robot.reassemble import load
from experiments.step6_real_robot.validate import RESULTS, outside_torque

ACTIONS = ("Pick", "Insert", "Remove", "Place")
ALPHA = 0.05
OPEN_M = 0.08
STILL_ROWS = SIM_HZ // 2        # a moving gripper reports its width only every 0.07 to 0.4 s
SENSED = DATA / "sensed"


def gripper_state(width):
    """(closing, holding) per row from the width trace alone: no gripper commands were recorded."""
    closing = width < OPEN_M - FULLY_CLOSED_M
    still = np.abs(width - lag(width, STILL_ROWS)) < 0.0005
    return closing, closing & still & (width > FULLY_CLOSED_M)


def action_segments(paths, model) -> dict:
    """{action: [(the segment as the physics checks read it, whether it succeeded)]} over some recordings."""
    out = {action: [] for action in ACTIONS}
    for path in paths:
        r = load(path)
        kept = SENSED / f"{path.stem}.npy"                 # the hand force takes minutes per recording
        if not kept.exists():
            np.save(kept, hand_wrench(model, r["q"], outside_torque(model, r)).astype(np.float32))
        closing, holding = gripper_state(r["width"])
        no_target = np.zeros((len(closing), 1))            # no targets were recorded: the jam check stays silent
        s = {"force": np.load(kept), "width": r["width"], "close_cmd": closing, "grasped": holding,
             "q": no_target, "target": no_target}
        for first, end, text, succeeded in r["segments"]:
            if text.split()[0] in out and end - first >= 10:       # the checks look ten rows back; one insert has three
                out[text.split()[0]].append(({k: v[first:end] for k, v in s.items()}, succeeded))
    return out


def flagged(checks, threshold, segments) -> dict:
    """How many segments raise an alarm, with an exact 95% interval, and which check raised each first."""
    rows = [first_alarm(checks.score(s), threshold) for s in segments]
    raised = [checks.name(s, row) for s, row in zip(segments, rows) if row is not None]
    low, high = binomtest(len(raised), len(segments)).proportion_ci(0.95, method="exact")
    return {"flagged": len(raised), "of": len(segments), "interval_95": [round(low, 3), round(high, 3)],
            "raised_by": dict(Counter(raised))}


def gripper_signs(segments) -> dict:
    """Two plain signs, counted over segments: the gripper shut on nothing at some point; it still holds at the end."""
    return {"of": len(segments), "shut_on_nothing": sum(bool(channels(s)[:, 1].any()) for s in segments),
            "holding_at_end": sum(bool(s["grasped"][-1]) for s in segments)}


def main():
    tool = json.loads((RESULTS / "model_check_port.json").read_text(encoding="utf-8"))
    model = fr3(tool["tool_mass_kg"], tool["tool_com_m"])
    train, test = ([DATA / "port" / f"{name}.h5" for name in (DATA / "splits" / f"{part}_split1.txt").read_text().split()]
                   for part in ("train", "test"))
    SENSED.mkdir(exist_ok=True)
    scale_part, threshold_part, test_part = (action_segments(paths, model) for paths in (train[::2], train[1::2], test))
    out = {}
    for action in ACTIONS:
        def pick(parts, wanted):
            return [s for part in parts for s, succeeded in part[action] if succeeded == wanted]

        checks = PhysicsChecks().fit(pick([scale_part], True))
        normal = pick([threshold_part], True)
        threshold = conformal_threshold([held_score(checks.score(s)).max() for s in normal], ALPHA)
        out[action] = {
            "scale_segments": len(pick([scale_part], True)), "threshold_segments": len(normal),
            "scales": checks.scale.round(3).tolist(), "threshold": round(threshold, 3),
            "test_successes": flagged(checks, threshold, pick([test_part], True)),
            "test_failures": flagged(checks, threshold, pick([test_part], False)),
            "training_recording_failures": flagged(checks, threshold, pick([scale_part, threshold_part], False)),
            "signs_in_test_successes": gripper_signs(pick([test_part], True)),
            "signs_in_test_failures": gripper_signs(pick([test_part], False)),
        }
    (RESULTS / "detection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
