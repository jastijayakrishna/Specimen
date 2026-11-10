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
