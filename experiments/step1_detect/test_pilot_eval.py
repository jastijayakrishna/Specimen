import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("pilot_eval", Path(__file__).parents[1] / "scripts" / "pilot_eval.py")
pe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe)


def run(success, mishap_row=None, alarm_row=None, rows=300):
    score = np.zeros(rows)
    if alarm_row is not None:
        score[alarm_row:alarm_row + 10] = 5.0
    e = {"success": np.array([success]), "mishap_applied": mishap_row is not None,
         "mishap_row": -1 if mishap_row is None else mishap_row}
    return e, {"score": score}, None


def test_drops_are_scored_as_events_too_whether_or_not_the_robot_recovers():
    pe._cache.clear()
    pe._cache[("X", "clean", 0)] = [run(True), run(True), run(True)]
    pe._cache[("X", "drop", 0)] = [run(True, 100, 110),      # noticed at once, and the robot recovered
                                   run(False, 100, 250),     # failed, and the alarm came 1.5 s late
                                   run(True, 100, None),     # recovered, never noticed
                                   run(True, 100, 40)]       # the alarm came before the drop: not a notice
    pe._cache[("X", "bump", 0)] = []
    out = pe.evaluate("X", 0, lambda s: s["score"], None, {"calibrated": 1.0})["drop"]
    pe._cache.clear()
    assert out["mishap_applied"] == 4 and out["failures"] == 1 and out["recovered"] == 3
    assert out["noticed_rate@calibrated"] == 0.25
    assert out["catch_rate@calibrated"] == 0.0


def test_a_job_without_a_grasp_gets_its_reach_deadline_from_the_runs_at_this_error_level_not_from_level_0():
    first_touch_at = lambda row: ({"robot_contact_n": (np.arange(400) >= row) * 1.0}, None, None)
    never_reached = run(False, 100, 240, rows=400)            # alarm 1.4 s after the bump, 0.4 s after the policy's deadline
    never_reached[0]["robot_contact_n"] = np.zeros(400)
    pe._cache.clear()
    pe._cache[("PushCube-v1", "train", 0)] = [first_touch_at(50)] * 10       # the demo replays pilot_eval finds on disk
    pe._cache[("PushCube-v1", "train", 1)] = [first_touch_at(200)] * 10      # the policy's own runs, loaded at level 1
    pe._cache[("PushCube-v1", "clean", 1)] = [run(True), run(True), run(True)]
    pe._cache[("PushCube-v1", "drop", 1)] = []
    pe._cache[("PushCube-v1", "bump", 1)] = [never_reached]
    out = pe.evaluate("PushCube-v1", 1, lambda s: s["score"], None, {"calibrated": 1.0})["bump"]
    pe._cache.clear()
    assert out["onset_kinds"] == {"never reached": 1}
    assert out["catch_rate@calibrated"] == 1.0
