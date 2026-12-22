"""The verdicts of Stages P, T1-T4, DV, Q2, Q3, ID, IB, SN, SN2, MG, TW, TM and TP rebuild from their saved test rows: every count and verdict
exactly, every p value to 1e-9."""

import json
import math
from typing import Any

import numpy as np
import pytest

from robot import (
    certify,
    hidden_damage,
    identify,
    identify_free,
    identify_sensed,
    identify_sensed2,
    margin,
    new_moves,
    playground,
    ppo,
    ppo_moves,
    twin,
    twin_baselines,
    twin_calibrate,
    twin_fix,
    twin_mismatch,
)
from robot.checkpoint import read_json, read_trials


def same(rebuilt: Any, saved: Any) -> bool:
    """Equal as saved JSON, floats to 1e-9: exact tests and rank tests differ in their last bits between platforms."""
    return close(json.loads(json.dumps(rebuilt)), saved)


def close(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9) or math.isnan(a) and math.isnan(b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(close, a, b))
    return type(a) is type(b) and a == b


@pytest.mark.parametrize("robot", ["h1", "t1", "pg_g1", "bh2"])
def test_stages_p_t1b_and_t4(robot: str) -> None:
    saved = read_json(new_moves.OUT)[robot]
    rows = saved["test"]["rows"]
    assert [r["seed"] for r in rows] == list(range(new_moves.TEST_SEED[robot], new_moves.TEST_SEED[robot] + new_moves.TEST_N))
    assert same(new_moves.tested(rows), {k: saved[k] for k in ("test", "success")})


@pytest.mark.parametrize(("stage", "rule"), [(ppo, "verdict"), (ppo_moves, "success")])
def test_stages_q2_and_q3(stage: Any, rule: str) -> None:
    saved = read_json(stage.OUT)
    rows = saved["test"]["rows"]
    assert [r["seed"] for r in rows] == list(range(stage.TEST_SEED, stage.TEST_SEED + stage.TEST_N))
    assert same(stage.tested(rows), {k: saved[k] for k in ("test", rule)})


@pytest.mark.parametrize("robot", ["t1", "pg_g1", "bh", "bh2"])
def test_stages_t1_to_t3b(robot: str) -> None:
    saved, rows = read_json(playground.out(robot)), read_trials(playground.trials(robot))
    first = playground.SPECS[robot]["seed"] + 20_000
    assert [r["seed"] for r in rows] == list(range(first, first + playground.TEST_N))
    adopted = [name for name, p in saved["practices"].items() if p["adopted"]]
    assert same(playground.tested(rows, adopted, saved["screen"]["test_strength"]), saved["test"])


def test_stage_dv() -> None:
    saved, pushes = read_json(hidden_damage.OUT), read_trials(hidden_damage.TRIALS)
    seeds = list(range(hidden_damage.PUSH_SEED, hidden_damage.PUSH_SEED + hidden_damage.PUSH_N))
    for robot, result in saved.items():
        assert all([r["seed"] for r in rows] == seeds for rows in pushes[robot].values())
        levels = hidden_damage.judged(pushes[robot], result["walks"])
        assert same(levels, result["levels"]) and same(levels["healthy 1.0"]["falls"], result["healthy_falls"])


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stages_id_to_tw(robot: str) -> None:
    for stage, rebuilt in ((identify, lambda t: identify.analysed(robot, t["conditions"], t["rows"], t["torque"])),
                           (identify_free, lambda t: identify.analysed(robot, t["conditions"], t["rows"], t["torque"])),
                           (identify_sensed, lambda t: identify_sensed.summarised(robot, t)), (identify_sensed2, lambda t: identify_sensed2.summarised(robot, t)),
                           (margin, margin.analysed), (twin, twin.analysed)):
        assert same(rebuilt(read_trials(stage.TRIALS)[robot]), read_json(stage.OUT)[robot]), stage.__name__
    for stage, out, trials in (("tm", twin_mismatch.OUT, twin_mismatch.TRIALS), ("tp", twin_mismatch.P_OUT, twin_mismatch.P_TRIALS)):
        assert same(twin_mismatch.analysed(read_trials(twin.TRIALS)[robot], read_trials(trials)[robot], stage), read_json(out)[robot]), stage
    t2 = read_trials(twin.TRIALS2)[robot]
    assert same(twin.analysed(t2), read_json(twin.OUT2)[robot]), "twin2"
    for stage in ("tm2", "tp2", "tx-fit", "tx-sim"):
        out, trials = twin_mismatch.files(stage)
        assert same(twin_mismatch.analysed(t2, read_trials(trials)[robot], stage), read_json(out)[robot]), stage
    assert same(twin_fix.analysed(t2, read_trials(twin_fix.TRIALS)[robot]), read_json(twin_fix.OUT)[robot]), "twin_fix"
    tp2 = read_trials(twin_mismatch.files("tp2")[1])[robot]
    assert same(twin_calibrate.analysed(t2, tp2, read_trials(twin_calibrate.TRIALS)[robot]), read_json(twin_calibrate.OUT)[robot]), "twin_calibrate"
    fits = read_trials(identify_sensed2.TRIALS)[robot]
    assert same(twin_baselines.analysed(t2, fits["conditions"][: twin.TEST], np.array(fits["torque"])), read_json(twin_baselines.OUT)[robot]), "twin_baselines"
    s, saved = twin.sample(t2), read_json(certify.OUT)[robot]            # Stage PB; its Stage ST correction reads data/, not rebuilt here
    rebuilt = {"recorded_order": certify.budget(t2, s, slice(None)), "reverse_order": certify.budget(t2, s, slice(None, None, -1)),
               "held_out": certify.held_out(t2, s), "corrected_twin": certify.corrected_twin(t2, s)}
    assert same(rebuilt, {k: saved[k] for k in rebuilt}), "certify"
