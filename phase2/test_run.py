import numpy as np

from phase2 import run


def test_the_timer_step_is_when_99_percent_of_the_successful_calibration_runs_had_ended(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "policy" / "J"
    folder.mkdir(parents=True)
    for i in range(100):
        np.savez(folder / f"calib_{i}.npz", ok=True, steps=31 + i)
    np.savez(folder / "calib_100.npz", ok=False, steps=500)
    np.savez(folder / "train_0.npz", ok=True, steps=900)
    monkeypatch.chdir(tmp_path)
    assert run.timer_step("J") == 129
