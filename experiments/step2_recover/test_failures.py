import numpy as np

from experiments.step2_recover.failures import cause


def run(alarm_row=-1, mishap_row=100, fix_steps=6, cube_xy_after=(0.0, 0.0), moved_at=150, rows=400):
    pose = np.zeros((rows, 1, 7), dtype=np.float32)
    pose[:, 0, 2] = 0.02
    pose[moved_at:, 0, :2] = cube_xy_after
    return {"q": np.zeros((rows, 9)), "obj_pose": pose, "grasp": np.zeros((rows, 1), dtype=bool), "mishap_applied": True,
            "mishap_row": mishap_row, "alarm_row": alarm_row, "fix_steps": fix_steps}


def test_each_failed_run_gets_the_first_cause_that_applies():
    assert cause(run()) == "no alarm"
    assert cause(run(alarm_row=60)) == "the fix was spent before the mishap"
    assert cause(run(alarm_row=120, cube_xy_after=(0.3, 0.0), moved_at=110)) == "object already out of reach at the alarm"
    assert cause(run(alarm_row=120, cube_xy_after=(0.3, 0.0))) == "object lost during the fix"
    assert cause(run(alarm_row=120)) == "retry failed with the object in reach"
    assert cause(run(alarm_row=120, fix_steps=2, cube_xy_after=(0.3, 0.0))) == "retry failed with the object in reach"   # the fix ended at row 130, before the cube moved
