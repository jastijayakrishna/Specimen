"""Tests for atomic checkpoints and deterministic resume."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from robot.checkpoint import Checkpoint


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


def test_collect_in_runs_only_the_remaining_tasks_in_order(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    Checkpoint(path, {"protocol": 1}).collect("rows", range(5), lambda _: -1)
    rows = Checkpoint(path, {"protocol": 1}).collect_in("rows", list(range(12)), abs, workers=2)
    assert rows == [-1] * 5 + list(range(5, 12))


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


@pytest.mark.parametrize("with_seed", [True, False])
def test_resume_checks_all_npz_column_lengths(tmp_path, with_seed):
    from robot.checkpoint import stored_rows

    path = tmp_path / "partial.npz"
    if with_seed:
        np.savez(path, seed=[1], signal=[1, 2])
    else:
        np.savez(path, cmd=[1], signal=[1, 2])
    with pytest.raises(ValueError, match="length"):
        stored_rows(path)


def test_quiet_checkpoint_can_resume_without_seed_column(tmp_path):
    from robot.checkpoint import keep

    path = tmp_path / "quiet.npz"
    np.savez(tmp_path / "quiet.partial.npz", cmd=[[1, 2]], mishap_row=[-1])
    visited = []

    def record(i):
        visited.append(i)
        return {"cmd": [i + 1, 2], "mishap_row": -1}

    keep(path, 2, record)
    assert visited == [1]
    with np.load(path) as data:
        assert data["cmd"].tolist() == [[1, 2], [2, 2]]


def test_oversized_partial_cannot_be_published(tmp_path):
    from robot.checkpoint import keep

    path = tmp_path / "quiet.npz"
    np.savez(tmp_path / "quiet.partial.npz", seed=[1, 2])
    with pytest.raises(ValueError):
        keep(path, 1, lambda _: {})
    assert not path.exists()


def test_failed_export_preserves_previous_csv(tmp_path):
    from robot.recovery.sensor_factorial import export_trials

    path = tmp_path / "trials.csv"
    path.write_bytes(b"previous export")
    with pytest.raises(FileNotFoundError):
        export_trials(tmp_path, path)
    assert path.read_bytes() == b"previous export"


def test_export_rejects_raw_json_destination(tmp_path):
    from robot.recovery.sensor_factorial import export_trials

    path = tmp_path / "feasibility-g1.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="CSV"):
        export_trials(tmp_path, path)
    assert path.read_bytes() == b"{}"


def test_practice_rejects_history_from_different_seed_block(tmp_path):
    from unittest.mock import Mock

    from robot.recovery.practice import practise

    path = tmp_path / "practice.csv"
    path.write_text("111,1.5,0,-1,0,nan\n")
    with pytest.raises(ValueError, match="history"):
        practise(Mock(), path, 222, (1.0, 2.0), np.array([]), {}, runs=1)


def test_simultaneous_publications_leave_one_complete_archive(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from robot.checkpoint import load_npz, save_npz_atomic

    path = tmp_path / "shared.npz"

    def publish(i):
        save_npz_atomic(path, {"seed": np.full(500, i)})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(publish, range(64)))
    seeds = load_npz(path)["seed"]
    assert seeds.shape == (500,) and 0 <= seeds[0] < 64 and np.all(seeds == seeds[0])
    assert list(tmp_path.iterdir()) == [path]


def test_checkpoints_record_their_code_version_and_refuse_stale_rows(tmp_path: Path) -> None:
    import json

    from robot import checkpoint

    path = tmp_path / "run.json"
    Checkpoint(path, {"protocol": 1}).collect("rows", range(3), abs)
    assert json.loads(path.read_text())["made"]["simulation"] == checkpoint.SIMULATION
    stale = json.loads(path.read_text())
    stale["made"]["simulation"] -= 1
    path.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="stale"):
        Checkpoint(path, {"protocol": 1})
    legacy = {"plan": {"protocol": 1}, "rows": {"rows": [0, 1]}}
    path.write_text(json.dumps(legacy))
    with pytest.warns(UserWarning, match="predates"):
        rows = Checkpoint(path, {"protocol": 1}).collect("rows", range(3), abs)
    assert rows == [0, 1, 2] and "made" not in json.loads(path.read_text())
