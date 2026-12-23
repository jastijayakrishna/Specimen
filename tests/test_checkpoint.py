"""Tests for atomic checkpoints and deterministic resume."""

import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

from robot.checkpoint import Checkpoint, read_json, write_json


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


@pytest.mark.parametrize("damaged", ["", '{"plan": {"protocol": 1}, "ro', '{"plan": {"protocol": 1}}', "[1]"])
def test_a_damaged_checkpoint_says_what_to_do_and_is_left_alone(damaged: str, tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.write_text(damaged)
    with pytest.raises(ValueError, match="delete it"):
        Checkpoint(path, {"protocol": 1})
    assert path.read_text() == damaged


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


def test_resuming_with_changed_code_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from robot import checkpoint

    path = tmp_path / "run.json"
    Checkpoint(path, {"protocol": 1}).collect("rows", range(3), abs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Checkpoint(path, {"protocol": 1})
    monkeypatch.setattr(checkpoint, "code", lambda: "other")
    with pytest.warns(UserWarning, match="was written with"):
        Checkpoint(path, {"protocol": 1})


@pytest.mark.parametrize(("winerror", "times", "written"), [(32, 5, True), (32, 6, False), (None, 1, False)])
def test_a_file_held_for_a_moment_by_another_program_is_written_and_any_other_refusal_is_not_hidden(
        winerror: int | None, times: int, written: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, replace, refused = tmp_path / "a.json", Path.replace, []

    def held(source: Path, target: Path) -> Path:
        if len(refused) < times:
            refused.append(1)
            error = PermissionError("held")
            error.winerror = winerror  # type: ignore[attr-defined,assignment]
            raise error
        return replace(source, target)

    write_json(path, {"a": 1})
    monkeypatch.setattr(Path, "replace", held)
    if written:
        write_json(path, {"a": 2})
    else:
        with pytest.raises(PermissionError):
            write_json(path, {"a": 2})
    assert read_json(path) == {"a": 2 if written else 1} and [f.name for f in tmp_path.iterdir()] == ["a.json"]


def test_the_workers_of_a_killed_run_end_with_it(tmp_path: Path) -> None:
    beat, script = tmp_path / "beat", tmp_path / "killed.py"
    script.write_text(f"""
import os, sys, threading, time
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
from robot.checkpoint import Checkpoint
beat = Path({str(beat)!r})
def work(_):
    for k in range(300):
        beat.write_text(str(k))
        time.sleep(0.1)
def die():
    while not beat.exists():
        time.sleep(0.05)
    os._exit(9)
if __name__ == "__main__":
    threading.Thread(target=die).start()
    Checkpoint(Path({str(tmp_path / "run.json")!r}), {{}}).collect_in("rows", [0], work, 1)
""")
    assert subprocess.run([sys.executable, str(script)], check=False, timeout=60).returncode == 9
    time.sleep(1)
    last = beat.read_text()
    time.sleep(1)
    assert beat.read_text() == last
