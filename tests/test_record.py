from pathlib import Path

import numpy as np
import pytest

from catch.record import save_run


def test_a_saved_run_is_whole_or_absent_and_its_temporary_is_never_taken_for_a_run(tmp_path, monkeypatch):
    path = tmp_path / "runs" / "drop_5.npz"
    save_run(path, {"ok": np.True_})
    assert bool(np.load(path)["ok"]) and [p.name for p in path.parent.iterdir()] == ["drop_5.npz"]
    monkeypatch.setattr(Path, "replace", lambda tmp, final: None)       # stopped between writing and renaming
    save_run(tmp_path / "runs" / "drop_6.npz", {"ok": np.True_})
    assert [p.name for p in path.parent.glob("drop_*.npz")] == ["drop_5.npz"]


@pytest.mark.sim
def test_recorder_logs_five_physics_rows_per_control_step():
    from catch.record import Recorder
    from catch.sim import make_env
    env = make_env("PickCube-v1")
    env.reset(seed=0)
    rec = Recorder(env)
    rec.start()
    hold = env.unwrapped.agent.robot.get_qpos()[0, :8].numpy().copy()
    hold[7] = 1.0
    for _ in range(20):
        _, _, _, _, info = env.step(hold)
        rec.on_control_step(hold, info)
    ep = rec.episode()
    env.close()
    assert ep["q"].shape == (100, 9) and ep["qd"].shape == (100, 9) and ep["target"].shape == (100, 9)
    assert ep["joint_torque"].shape == (100, 7)
    assert ep["tau_ext_true"].shape == (100, 7) and ep["hand_force_true"].shape == (100, 6)
    assert ep["robot_contact_n"].shape == (100,) and ep["grasp"].shape == (100, 1)
    assert ep["obj_contact_n"].shape == (100, 1) and ep["obj_pose"].shape == (100, 1, 7)
    assert ep["action"].shape == (20, 8) and ep["success"].shape == (20,) and ep["state"].shape[0] == 20
    assert ep["obj_contact_n"][-1, 0] > 0.3            # the cube rests on the table (0.63 N)
    assert ep["robot_contact_n"].max() < 0.5           # the arm holds still in free space
