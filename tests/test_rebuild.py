"""The verdicts of Stages CF, DV, ID, IB, SN, SN2, MG, TW, TM, TP, XF, AG, RG and AH rebuild from their saved test rows: every count and verdict
exactly, every p value to 1e-9."""

import json
import math
from typing import Any

import numpy as np
import pytest

from robot import (
    ageing,
    ageing_rivals,
    ageing_worlds,
    arms,
    fleet,
    gearbox,
    identify_sensed,
    identify_sensed2,
    real_g1,
    retrained,
    stethoscope,
    twin,
    twin_baselines,
    twin_mismatch,
)
from robot.checkpoint import read_json, read_trials
from robot.stages import certify, coin_flip, healthy_baseline, hidden_damage, identify, identify_free, margin, twin_calibrate, twin_fix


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


def test_stage_cf() -> None:
    assert same(coin_flip.analysed(read_trials(coin_flip.TRIALS)), read_json(coin_flip.OUT))


def test_hidden_danger_of_stages_st_and_hb() -> None:
    saved, first = read_json(healthy_baseline.OUT), read_json(stethoscope.OUT)
    for robot, trials in read_trials(healthy_baseline.TRIALS).items():
        rebuilt = healthy_baseline.hidden(robot, trials)
        assert same(rebuilt, saved[robot]["hidden"])
        assert rebuilt["stethoscope"]["single_run"] == {k: first[robot]["masking"][k] for k in ("dangerous", "silent")}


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
    wrong = {k: read_trials(twin_mismatch.files(k)[1])[robot] for k in twin_calibrate.SIMULATED if k != "tw2"}
    assert same(twin_calibrate.analysed(t2, wrong, read_trials(twin_calibrate.TRIALS)[robot]), read_json(twin_calibrate.OUT)[robot]), "twin_calibrate"
    fits = read_trials(identify_sensed2.TRIALS)[robot]
    assert same(twin_baselines.analysed(t2, fits["conditions"][: twin.TEST], np.array(fits["torque"])), read_json(twin_baselines.OUT)[robot]), "twin_baselines"
    s, saved = twin.sample(t2), read_json(certify.OUT)[robot]            # Stage PB; its Stage ST correction reads data/, not rebuilt here
    rebuilt = {"recorded_order": certify.budget(t2, s, slice(None)), "reverse_order": certify.budget(t2, s, slice(None, None, -1)),
               "held_out": certify.held_out(t2, s), "corrected_twin": certify.corrected_twin(t2, s)}
    assert same(rebuilt, {k: saved[k] for k in rebuilt}), "certify"


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_xf(robot: str) -> None:
    assert same(fleet.analysed(read_trials(fleet.TRIALS)[robot], fleet.library(robot)), read_json(fleet.OUT)[robot])


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_reusing_stage_xf_s_calibration_units_changes_no_verdict(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, limit = read_json(fleet.OUT)[robot], fleet.limit
    monkeypatch.setattr(twin, "BOOT", 1)
    monkeypatch.setattr(fleet, "limit", lambda healthy: limit(healthy) * fleet.CALIBRATION / (fleet.CALIBRATION - 1))
    wider = fleet.analysed(read_trials(fleet.TRIALS)[robot], fleet.library(robot))
    assert saved["calibration_units"] == fleet.CALIBRATION and wider["verdicts"] == saved["verdicts"] and wider["healthy"] == saved["healthy"]
    moved = [wider[g]["answers"][k]["cleared"] - saved[g]["answers"][k]["cleared"] for g in ("known", "foreign") for k in ("dangerous", "other")]
    assert moved == [0, 0, 0, {"h1": 2, "g1": 1}[robot]]


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_ag(robot: str) -> None:
    assert same(ageing.analysed(read_trials(ageing.TRIALS)[robot]), read_json(ageing.OUT)[robot])


def test_stage_ar() -> None:
    aged = read_trials(ageing.TRIALS)
    assert same({robot: ageing_rivals.analysed(t, aged[robot]) for robot, t in read_trials(ageing_rivals.TRIALS).items()}, read_json(ageing_rivals.OUT))


def test_stage_am() -> None:
    assert same(arms.analysed(read_trials(arms.TRIALS)), read_json(arms.OUT))


def test_stage_wr() -> None:
    aged = read_trials(ageing.TRIALS)
    assert same({robot: retrained.analysed(t, aged[robot]) for robot, t in read_trials(retrained.TRIALS).items()}, read_json(retrained.OUT))


def test_stage_gb() -> None:
    assert same(gearbox.analysed(read_trials(gearbox.TRIALS)), read_json(gearbox.OUT))


def test_stage_rg() -> None:
    simulated = read_trials(ageing.TRIALS)["g1"]
    for stage, trials in read_trials(real_g1.TRIALS).items():
        assert same(real_g1.analysed(trials, simulated), read_json(real_g1.OUT)[stage]), stage


def test_stage_ah() -> None:
    saved = read_json(ageing_worlds.OUT)
    for robot, worlds in read_trials(ageing_worlds.TRIALS).items():
        for world, trials in worlds.items():
            assert same(ageing_worlds.analysed(trials), saved[robot][world]), (robot, world)
    assert same(ageing_worlds.verdicts({r: saved[r] for r in ageing_worlds.BASE}), saved["verdicts"])
    capped = read_json(ageing_worlds.OUT2)
    assert same({robot: ageing_worlds.analysed_capped(t) for robot, t in read_trials(ageing_worlds.TRIALS2).items()}, capped)
