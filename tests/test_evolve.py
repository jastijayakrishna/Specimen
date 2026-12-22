"""A run of the evolution strategies stopped and started again is the run done in one go."""

from pathlib import Path

import numpy as np
import pytest

from robot.checkpoint import Checkpoint
from robot.recovery import evolve


def run(path: Path, stop_after: int | None = None) -> list:
    calls = 0

    def score(thetas: list[np.ndarray], ids: list[int]) -> np.ndarray:
        nonlocal calls
        calls += 1
        if stop_after is not None and calls > stop_after:
            raise KeyboardInterrupt
        return np.array([[-np.sum((t - np.linspace(-1, 1, 5)) ** 2) + 0.01 * i for i in ids] for t in thetas])

    return evolve.evolve(Checkpoint(path, {}), "theta", np.zeros(5), np.random.default_rng(3), score, np.arange(10, 100), list(range(10)), 0.1, 0.05, "test")


def test_a_stopped_run_started_again_is_the_run_done_in_one_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evolve, "GENERATIONS", 12)
    whole = run(tmp_path / "whole.json")
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "split.json", stop_after=7)
    assert len(Checkpoint(tmp_path / "split.json", {}).rows["generations"]) == 7
    assert run(tmp_path / "split.json") == whole
