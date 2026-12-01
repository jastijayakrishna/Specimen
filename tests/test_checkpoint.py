"""Tests for atomic checkpoints and deterministic resume across search methods."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from robot import compare_search
from robot.checkpoint import Checkpoint
from robot.claim import DIM


def test_interruption_reuses_completed_rows_and_rejects_another_plan(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    seen: list[int] = []

    def stop_at_eleven(seed: int) -> dict[str, int]:
        if seed == 11:
            raise RuntimeError("interrupted")
        seen.append(seed)
        return {"seed": seed}

    with pytest.raises(RuntimeError, match="interrupted"):
        Checkpoint(path, {"protocol": 1}).collect("trials", range(16), stop_at_eleven)

    def finish(seed: int) -> dict[str, int]:
        seen.append(seed)
        return {"seed": seed}

    rows = Checkpoint(path, {"protocol": 1}).collect("trials", range(16), finish)
    assert seen == list(range(16))
    assert rows == [{"seed": seed} for seed in seen]
    with pytest.raises(ValueError, match="plan"):
        Checkpoint(path, {"protocol": 2})


def test_process_exit_during_batch_keeps_the_previous_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "terminated.json"
    script = """
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from robot.checkpoint import Checkpoint
def episode(seed):
    if seed == 11:
        os._exit(87)
    return seed
Checkpoint(Path(sys.argv[2]), {"protocol": 1}).collect("trials", range(16), episode)
"""
    repo_root = Path(__file__).resolve().parents[1]
    child = subprocess.run([sys.executable, "-I", "-c", script, str(repo_root), str(path)], check=False)
    assert child.returncode == 87
    resumed = Checkpoint(path, {"protocol": 1})
    assert resumed.rows["trials"] == list(range(8))
    visited: list[int] = []

    def episode(seed: int) -> int:
        visited.append(seed)
        return seed

    assert resumed.collect("trials", range(16), episode) == list(range(16))
    assert visited == list(range(8, 16))


@pytest.mark.parametrize("method", compare_search.METHODS)
def test_search_resume_reproduces_uninterrupted_recording(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str) -> None:
    first_seed = 340000
    stop = False
    seen: list[int] = []

    def fake_roll(walker, seed, strength, threshold, expected, select, learned=None):
        if stop and seed == first_seed + 13:
            raise RuntimeError("interrupted")
        seen.append(seed)
        x = np.full(DIM, seed % 7 / 7)
        survived = select is not None and select(x)[0] >= 0.25
        if learned:
            learned(x, float(survived))
        return not survived, True

    monkeypatch.setattr(compare_search, "roll", fake_roll)

    def run_practice(root: Path) -> dict:
        return compare_search.practice(None, method, first_seed, 1, np.zeros((40, 4)), {}, root, {"revision": 1})

    uninterrupted = run_practice(tmp_path / "reference")
    stop = True
    with pytest.raises(RuntimeError, match="interrupted"):
        run_practice(tmp_path / "resumed")
    seen.clear()
    stop = False
    resumed = run_practice(tmp_path / "resumed")
    assert seen[0] == first_seed + 13
    assert resumed == uninterrupted
    paths = [tmp_path / name / f"search-{method}-{first_seed}.json" for name in ("reference", "resumed")]
    assert json.loads(paths[0].read_text(encoding="utf-8")) == json.loads(paths[1].read_text(encoding="utf-8"))
