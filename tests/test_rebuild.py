"""The verdicts of Stages P, T1-T4, DV, Q2 and Q3 rebuild exactly from their saved test rows."""

import json
from typing import Any

import pytest

from robot import hidden_damage, new_moves, playground, ppo, ppo_moves
from robot.checkpoint import read_json, read_trials


def same(value: Any) -> Any:
    return json.loads(json.dumps(value))


@pytest.mark.parametrize("robot", ["h1", "t1", "pg_g1", "bh2"])
def test_stages_p_t1b_and_t4(robot: str) -> None:
    saved = read_json(new_moves.OUT)[robot]
    rows = saved["test"]["rows"]
    assert [r["seed"] for r in rows] == list(range(new_moves.TEST_SEED[robot], new_moves.TEST_SEED[robot] + new_moves.TEST_N))
    assert same(new_moves.tested(rows)) == {k: saved[k] for k in ("test", "success")}


@pytest.mark.parametrize(("stage", "rule"), [(ppo, "verdict"), (ppo_moves, "success")])
def test_stages_q2_and_q3(stage: Any, rule: str) -> None:
    saved = read_json(stage.OUT)
    rows = saved["test"]["rows"]
    assert [r["seed"] for r in rows] == list(range(stage.TEST_SEED, stage.TEST_SEED + stage.TEST_N))
    assert same(stage.tested(rows)) == {k: saved[k] for k in ("test", rule)}


@pytest.mark.parametrize("robot", ["t1", "pg_g1", "bh", "bh2"])
def test_stages_t1_to_t3b(robot: str) -> None:
    saved, rows = read_json(playground.out(robot)), read_trials(playground.trials(robot))
    first = playground.SPECS[robot]["seed"] + 20_000
    assert [r["seed"] for r in rows] == list(range(first, first + playground.TEST_N))
    adopted = [name for name, p in saved["practices"].items() if p["adopted"]]
    assert same(playground.tested(rows, adopted, saved["screen"]["test_strength"])) == saved["test"]


def test_stage_dv() -> None:
    saved, pushes = read_json(hidden_damage.OUT), read_trials(hidden_damage.TRIALS)
    seeds = list(range(hidden_damage.PUSH_SEED, hidden_damage.PUSH_SEED + hidden_damage.PUSH_N))
    for robot, result in saved.items():
        assert all([r["seed"] for r in rows] == seeds for rows in pushes[robot].values())
        levels = same(hidden_damage.judged(pushes[robot], result["walks"]))
        assert levels == result["levels"] and levels["healthy 1.0"]["falls"] == result["healthy_falls"]
