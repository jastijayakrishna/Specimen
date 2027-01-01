"""Every result rebuilds from its saved trials: counts and verdicts exactly, floats to 1e-9."""

import json
import math
from typing import Any

import pytest

from robot import (
    ageing,
    ageing_calendar,
    ageing_everyday,
    ageing_motors,
    ageing_rivals,
    ageing_stronger,
    ageing_worlds,
    brains,
    gearbox,
    informed,
    layer,
    real_g1,
    real_g1_loads,
    repeated,
    retrained,
    stop,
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


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_ag(robot: str) -> None:
    assert same(ageing.analysed(read_trials(ageing.TRIALS)[robot]), read_json(ageing.OUT)[robot])


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_rm(robot: str) -> None:
    saved = read_json(ageing_motors.OUT)
    assert same(ageing_motors.analysed(read_trials(ageing_motors.TRIALS)[robot]), saved[robot])
    assert saved["verdicts"] == {v: all(saved[r]["verdicts"][v] for r in ageing_motors.BASE) for v in ("rm1", "rm2", "rm3", "rm4")}


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_el(robot: str) -> None:
    saved = read_json(ageing_everyday.OUT)
    assert same(ageing_everyday.analysed(read_trials(ageing_everyday.TRIALS)[robot]), saved[robot])
    assert saved["verdicts"] == {v: all(saved[r]["verdicts"][v] for r in ageing_everyday.BASE) for v in ("el1", "el2", "el3", "el4", "el5", "el6")}


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_sc(robot: str) -> None:
    saved, trials = read_json(ageing_stronger.OUT), read_trials(ageing_stronger.TRIALS)[robot]
    assert same(ageing_stronger.analysed(trials), saved[robot])
    assert saved["verdicts"] == {"sc1": True, "sc2": True, "sc3": True, "sc4": True, "sc5": True, "sc6": False}
    assert same(ageing_calendar.analysed(read_trials(ageing_calendar.TRIALS)[robot], trials), read_json(ageing_calendar.OUT)[robot])


def test_stage_ar() -> None:
    aged = read_trials(ageing.TRIALS)
    assert same({robot: ageing_rivals.analysed(t, aged[robot]) for robot, t in read_trials(ageing_rivals.TRIALS).items()}, read_json(ageing_rivals.OUT))


def test_stage_wr() -> None:
    aged = read_trials(ageing.TRIALS)
    assert same({robot: retrained.analysed(t, aged[robot]) for robot, t in read_trials(retrained.TRIALS).items()}, read_json(retrained.OUT))


def test_stage_tl() -> None:
    saved = read_json(informed.OUT)
    assert same(informed.analysed(read_trials(informed.TRIALS)), saved)
    assert saved["verdicts"] == {"tl1": True, "tl2": False, "tl3": False, "tl4": False, "tl5": True, "tl6": True, "tl7": True}


def test_stage_tr() -> None:
    saved = read_json(repeated.OUT)
    assert same(repeated.analysed(read_trials(repeated.TRIALS)), saved)
    assert saved["verdicts"] == {"tr1": True, "tr2": True, "tr3": True}


def test_stage_gb() -> None:
    assert same(gearbox.analysed(read_trials(gearbox.TRIALS)), read_json(gearbox.OUT))


def test_stage_rg() -> None:
    simulated = read_trials(ageing.TRIALS)["g1"]
    for stage, trials in read_trials(real_g1.TRIALS).items():
        assert same(real_g1.analysed(trials, simulated), read_json(real_g1.OUT)[stage]), stage


def test_stage_rl() -> None:
    saved = read_json(real_g1_loads.OUT)
    assert same({pas: {robot: real_g1_loads.analysed(t) for robot, t in robots.items()} for pas, robots in read_trials(real_g1_loads.TRIALS).items()}, saved)
    assert saved["registered"]["10871"]["verdicts"] == {"rl1": False, "rl2": False, "rl3": False}
    assert [x["verdicts"] for x in saved["possible only"].values()] == [{"rl1": True, "rl2": True, "rl3": False}] * 3


def test_stage_ah() -> None:
    saved = read_json(ageing_worlds.OUT)
    for robot, worlds in read_trials(ageing_worlds.TRIALS).items():
        for world, trials in worlds.items():
            assert same(ageing_worlds.analysed(trials), saved[robot][world]), (robot, world)
    assert same(ageing_worlds.verdicts({r: saved[r] for r in ageing_worlds.BASE}), saved["verdicts"])
    capped = read_json(ageing_worlds.OUT2)
    assert same({robot: ageing_worlds.analysed_capped(t) for robot, t in read_trials(ageing_worlds.TRIALS2).items()}, capped)


def test_stage_ul() -> None:
    assert same(layer.analysed(read_trials(layer.FIRST[1])), read_json(layer.FIRST[0]))
    assert same(layer.by_motors(read_trials(layer.TRIALS)), read_json(layer.OUT))


def test_stage_ss_and_that_it_does_not_rest_on_one_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    trials, every = read_trials(stop.TRIALS), dict(brains.BRAINS)
    assert same(stop.analysed(trials), read_json(stop.OUT))
    for out in every:
        monkeypatch.setattr(brains, "BRAINS", {n: b for n, b in every.items() if n != out})
        met = stop.analysed([t for t in trials if t["task"][0] != out])["met"]
        assert met["SS2"] and met["SS6"] and met["SS7"], out


def test_stage_fh_and_that_it_does_not_rest_on_one_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    trials, every = read_trials(stop.FAIR_TRIALS), dict(brains.BRAINS)
    assert same(stop.fair(trials), read_json(stop.FAIR))
    for out in every:
        monkeypatch.setattr(brains, "BRAINS", {n: b for n, b in every.items() if n != out})
        met = stop.fair([t for t in trials if t["task"][0] != out])["met"]
        assert all(met.values()), out


def test_stage_ul_does_not_rest_on_one_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    every = dict(brains.BRAINS)
    for trials in (read_trials(layer.FIRST[1]), [t for t in read_trials(layer.TRIALS) if t["motors"] == "slow"]):
        for out in every:
            monkeypatch.setattr(brains, "BRAINS", {n: b for n, b in every.items() if n != out})
            met = layer.analysed([t for t in trials if t["task"][0] != out])["met"]
            assert met["UL3"] and met["UL4"] and met["UL6"], out
