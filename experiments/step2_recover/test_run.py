import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.step2_recover import report, run


def test_the_timer_step_is_when_99_percent_of_the_successful_calibration_runs_had_ended(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "policy" / "J"
    folder.mkdir(parents=True)
    for i in range(100):
        np.savez(folder / f"calib_{i}.npz", ok=True, steps=31 + i)
    np.savez(folder / "calib_100.npz", ok=False, steps=500)
    np.savez(folder / "train_0.npz", ok=True, steps=900)
    monkeypatch.chdir(tmp_path)
    assert run.timer_step("J") == 129


def test_a_run_left_half_saved_when_the_recording_was_stopped_is_not_read_as_a_run(tmp_path, monkeypatch):
    def stopped(self, target):
        raise KeyboardInterrupt
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setattr(run, "setup", lambda job: (None, None, None))
    monkeypatch.setattr(run, "episode", lambda *args: {"ok": np.True_, "steps": np.int32(40)})
    monkeypatch.setattr(sys, "argv", ["run", "J", "--arm", "none", "--sets", "clean", "--count", "1"])
    monkeypatch.setattr(Path, "replace", stopped)
    with pytest.raises(KeyboardInterrupt):
        run.main()
    assert len(list((tmp_path / "J" / "none").iterdir())) == 1      # the temporary file stays behind
    assert report.load(tmp_path / "J" / "none", "clean") == {}
