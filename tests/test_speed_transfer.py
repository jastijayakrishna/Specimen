"""Tests for the G1 speed-transfer pilot and failure-ledger audit."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from robot import speed_transfer as t
from robot import validation
from robot.checkpoint import Checkpoint, read_json
from robot.speed_transfer import best, practice


def test_failure_ledger_covers_every_original_failed_action_once() -> None:
    results = Path(__file__).resolve().parents[1] / "results"
    trials = json.loads((results / "speed-transfer.json").read_text(encoding="utf-8"))["trials"]
    expected = Counter(
        (phase, r["seed"], name)
        for phase, rows in trials.items()
        for r in rows
        for name, fell in r.get("falls", {}).items()
        if fell
    )
    assert not any(r[name]["fall"] for r in trials["quiet"] for name in ("carry_on", "quick", "stiff", "quicker"))
    with (results / "speed-transfer-failures.csv").open(newline="", encoding="utf-8") as source:
        ledger = list(csv.DictReader(source))
    assert Counter((r["phase"], int(r["seed"]), r["action"]) for r in ledger) == expected
    for r in ledger:
        assert float(r["height_m"]) < 0.5 or float(r["tilt_rad"]) > 0.8
        assert r["action"] not in r["surviving_actions"].split()


@pytest.mark.sim
@pytest.mark.parametrize("threshold", [np.inf, 0.0])
def test_quiet_shares_one_baseline_and_matches_separate_trials(monkeypatch: pytest.MonkeyPatch, threshold: float) -> None:
    walker = t.Walker("g1", noise=1)
    contact = read_json(t.ARCHIVE)["g1"]["both"]["contact_fit"]
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    build = t.build_episode
    episodes: list[int] = []

    def counted(*args, **kwargs):
        episodes.append(args[1])
        return build(*args, **kwargs)

    monkeypatch.setattr(t, "build_episode", counted)
    shared = t.quiet_case(walker, 411001, threshold)
    assert episodes == [411001]
    for name in t.NAMES[1:]:
        separate = validation.trial(walker, 411001, None, True, {"velocity": np.inf, "gyro": threshold}, t.MENU[name], forward_speed=t.TARGET)
        assert shared[name] == separate["gyro"]
        assert (shared[name]["alarm"] is None) == (threshold == np.inf)
        assert shared["carry_on"]["fall"] == separate["carry_on"]["fall"]


def test_shared_practice_preserves_both_learners_and_charges_cpu_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(t, "BLOCKS", 1)
    calls: list[tuple[int, str]] = []

    def fake_push(walker, seed, speed, strength, threshold, names):
        name, = names
        calls.append((seed, name))
        return {"seed": seed, "falls": {name: name == "quick"}, "alarm": 110, "cpu_s": 1.0}

    monkeypatch.setattr(t, "push", fake_push)
    progress = Checkpoint(tmp_path / "run.json", {})
    policies = t.train(None, 1, 1, progress)
    memory, fresh = (progress.rows[f"{method}-0"] for method in ("memory", "fresh"))
    shared = [b for a, b in zip(memory, fresh, strict=True) if a["falls"] == b["falls"]]
    assert shared and all(b["cpu_s"] == 0 and b["shared_cpu_s"] == 1 for b in shared)
    assert len(calls) == len(set(calls)) == t.SOURCE_N + 2 * max(t.CHECKS) - len(shared)
    assert len(memory) == len(fresh) == max(t.CHECKS)
    calls.clear()
    assert t.train(None, 1, 1, Checkpoint(progress.path, {})) == policies and not calls


def test_transfer_memory_is_separate_and_restarts_from_its_last_trial(tmp_path: Path) -> None:
    prior = [{"alarm": 120, "falls": {"stiff": False}}] * 4
    assert best(prior) == "stiff" and best([]) == "carry_on"
    stop = False

    def simulate(seed: int, name: str) -> dict:
        if stop and seed == 17:
            raise InterruptedError
        return {"seed": seed, "alarm": 110 if seed % 3 else None, "falls": {name: name == "quick"}}

    def run(path: str) -> list:
        return practice(Checkpoint(tmp_path / path, {"first": 10}), "target", 10, 20, prior, simulate)

    reference = run("continuous.json")
    stop = True
    with pytest.raises(InterruptedError):
        run("restarted.json")
    stop = False
    assert run("restarted.json") == reference
    assert len(prior) == 4 and all(len(row["falls"]) == 1 for row in reference)
