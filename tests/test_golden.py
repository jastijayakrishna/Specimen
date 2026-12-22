"""Golden master: a sample of every realistic-sensing archive re-simulated must give the archived outcome exactly.

The archive, not the code, is the authority: when the code is restructured, these trials must still come out the same.
Each sample is the first two pushes of a cohort and the first push on which the choices disagree."""

import copy
import csv
import json
from collections import deque
from typing import Any

import numpy as np
import pytest

from robot import core
from robot.checkpoint import read_json, read_trials
from robot.core import TEST_STRENGTH, build_episode, realistic_walker, to_alarm
from robot.paths import DATA, RESULTS
from robot.recovery import baselines, handback, limits, new_moves, notice, playground, ppo, ppo_moves, selector, validation
from robot.recovery.realistic_search import branches
from robot.stages import hidden_damage

pytestmark = pytest.mark.slow


def sample(rows: list[Any], outcomes: Any) -> list[Any]:
    """The first two rows and the first whose outcomes are not all the same."""
    split = next(r for r in rows if len(set(map(str, outcomes(r)))) > 1)
    return [*rows[:2], split]


@pytest.mark.parametrize(("robot", "file", "cohort"), [("g1", "selector-trials", "test"), ("h1", "selector-trials", "test"), ("h1", "selector-n2-trials", "practice")])
def test_stage_n_reading_and_every_choice(robot: str, file: str, cohort: str) -> None:
    walker, gyro = realistic_walker(robot)
    levers = selector.menu(robot)
    for row in sample(read_trials(RESULTS / f"{file}.json.gz")[robot][cohort], lambda r: [f is None for f in r["falls"].values()]):
        assert json.loads(json.dumps(selector.case(walker, gyro, levers, row["seed"], row["strength"]))) == row


@pytest.mark.parametrize("robot", ["g1", "h1"])
def test_stage_k_every_choice_from_the_gyro_alarm(robot: str) -> None:
    with (RESULTS / "realistic-search-trials.csv").open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["robot"] == robot and r["cohort"] == "test"]
    by_seed: dict[int, dict[str, Any]] = {}
    for r in rows:
        seen = by_seed.setdefault(int(r["seed"]), {"onset": int(r["onset"]), "alarm": int(r["alarm"]) if r["alarm"] else None, "falls": {}})
        seen["falls"][r["choice"]] = int(r["fall_row"]) if r["fall_row"] else None
    walker, gyro = realistic_walker(robot)
    menu = selector.menu(robot)
    for seed in sample(sorted(by_seed), lambda s: [f is None for f in by_seed[s]["falls"].values()]):
        want = by_seed[seed]
        got = branches(walker, gyro, {n: menu[n] for n in want["falls"] if n in menu and n != "carry_on"}, (seed, TEST_STRENGTH[robot]))
        assert (got["onset"], got["alarm"]) == (want["onset"], want["alarm"])
        assert got["falls"] == {n: f for n, f in want["falls"].items() if n in got["falls"]}


@pytest.mark.parametrize("robot", ["g1", "h1"])
def test_sensor_study_three_arms(robot: str) -> None:
    study = json.loads((RESULTS / "sensor-factorial.json").read_text())["plan"][robot]
    spec = json.loads((RESULTS / "validation-fresh.json").read_text())[robot]["both"]
    with (RESULTS / "sensor-factorial-trials.csv").open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["robot"] == robot and r["sensor_mode"] == "both" and r["cohort"] == "disturbed"]
    arms = ("carry_on", "gyro", "velocity")
    walker = realistic_walker(robot)[0]
    recovery = validation.stage_i_response(robot)
    for row in sample(rows, lambda r: [r[f"{a}_fall"] for a in arms]):
        got = validation.trial(walker, int(row["seed"]), study["strength"], True, spec["calibration"], recovery)
        assert got["onset"] == int(row["onset"])
        for arm in arms:
            assert int(got[arm]["fall"]) == int(row[f"{arm}_fall"])
            assert str(got[arm]["fall_row"] if got[arm]["fall_row"] is not None else "") == row[f"{arm}_fall_row"]
            if arm != "carry_on":
                assert str(got[arm]["alarm"] if got[arm]["alarm"] is not None else "") == row[f"{arm}_alarm"]


def test_stage_o_calibration_and_every_action() -> None:
    saved = read_trials(RESULTS / "notice-trials.json.gz")
    assert notice.calibrated("none") == saved["calibration"]["none"]
    thresholds = {k: v["gyro"] for k, v in saved["calibration"].items()}
    body = notice.Body()
    for row in sample(saved["test"], lambda r: [f is None for f in r["falls"].values()]):
        assert json.loads(json.dumps(notice.episode(body, thresholds, row["seed"], row["strength"]))) == row


@pytest.mark.parametrize("robot", ["h1", "t1", "pg_g1", "bh2"])
def test_stages_p_t1b_and_t4_knob_and_learned_moves(robot: str) -> None:
    saved = read_json(new_moves.OUT)[robot]
    for row in sample(saved["test"]["rows"], lambda r: [r.get("knob"), r.get("learned")]):
        assert json.loads(json.dumps(new_moves.test_case((robot, row["seed"], saved["theta"])))) == row


@pytest.mark.parametrize("robot", ["t1", "pg_g1", "bh", "bh2"])
def test_stages_t1_to_t3b_every_adopted_recovery(robot: str) -> None:
    saved = read_json(playground.out(robot))
    adopted = [[p["knobs"][k] for k in core.KNOBS] for p in saved["practices"].values() if p["adopted"]]
    for row in sample(read_trials(playground.trials(robot)), lambda r: [f is None for f in r["falls"]]):
        assert json.loads(json.dumps(playground.test_case((robot, row["seed"], saved["screen"]["test_strength"], adopted)))) == row


@pytest.mark.parametrize(("robot", "kind", "level"), [("g1", "strength", 0.5), ("h1", "friction", 1.0)])
def test_stage_dv_damage_hidden_from_the_owner(robot: str, kind: str, level: float) -> None:
    saved, name = read_json(hidden_damage.OUT)[robot], f"{kind} {level}"
    for row in sample(read_trials(hidden_damage.TRIALS)[robot][name], lambda r: [r["alone"], r["knob"]]):
        assert hidden_damage.push((robot, kind, level, saved["strength"], row["seed"])) == row
    assert json.loads(json.dumps(hidden_damage.quiet((robot, kind, level, hidden_damage.QUIET_SEED)))) == saved["walks"][name][0]


def test_stage_q3_moves_on_the_ppo_retrained_walker() -> None:
    saved = read_json(ppo_moves.OUT)
    thetas = {"stage_p": read_json(new_moves.OUT)["h1"]["theta"], "stage_q3": saved["theta"]}
    for row in sample(saved["test"]["rows"], lambda r: [r[k] for k in ppo_moves.ARMS]):
        assert json.loads(json.dumps(ppo_moves.test_case((row["seed"], thetas)))) == row


def test_stage_q_quiet_walking_and_every_rival() -> None:
    saved = json.loads(baselines.OUT.read_text())
    assert baselines.quiet(None) == saved["quiet_walking"]["original"]
    tuned, side = DATA / "baselines" / "finetune.json", DATA / "baselines" / "practice.json"
    if not (tuned.exists() and side.exists()):
        pytest.skip("the retrained weights and open-loop trajectory are in the local data archive")
    history = json.loads(tuned.read_text())["rows"]["generations"]
    best = saved["finetune"]["best"]["generation"]
    practice = json.loads(side.read_text())["rows"]
    plan = {
        "theta": json.loads(new_moves.OUT.read_text())["h1"]["theta"],
        "delta": next(h["delta"] for h in history if h["generation"] == best),
        "tuned_gyro": saved["quiet_walking"]["retrained"]["gyro"],
        "gains": practice["gains"][0],
        "trajectory": practice["trajectory"][0],
    }
    rivals = ("knob", "learned", "open_loop", "feedback", "retrained")
    for row in sample(saved["test"]["rows"], lambda r: [r[k] for k in rivals]):
        assert baselines.test_case((row["seed"], plan)) == row


def test_stage_q2_ppo_and_es_retrained_walkers() -> None:
    if not (DATA / "baselines" / "finetune.json").exists():
        pytest.skip("Stage Q's retrained weights are in the local data archive")
    saved = read_json(ppo.OUT)
    gyro = {k: v["gyro"] for k, v in saved["quiet_walking"].items()}
    plan = {"theta": read_json(new_moves.OUT)["h1"]["theta"], "ppo": {"delta": saved["training"]["delta"], "gyro": gyro["ppo"]}, "es": {"delta": ppo.es_delta(), "gyro": gyro["es"]}}
    for row in sample(saved["test"]["rows"], lambda r: [r[k] for k in ("knob", "moves", "ppo", "es")]):
        assert json.loads(json.dumps(ppo.test_case((row["seed"], plan)))) == row


@pytest.mark.parametrize("key", ["r", "s", "sl"])
def test_stages_r_s_and_sl_torque_and_speed_limits_and_delay(key: str) -> None:
    stage = limits.STAGES[key]
    saved = read_trials(RESULTS / stage.trials.name)
    gyro = saved["calibration"]["gyro"]
    theta = json.loads(new_moves.OUT.read_text())["h1"]["theta"]
    walker, levers = core.limited(stage.lag, stage.speed), selector.menu("h1")
    moves = core.network(new_moves.unpack(np.array(theta), "h1"), walker)
    for row in sample(saved["rows"], lambda r: [f is None for f in r["falls"].values()]):
        got = selector.case(walker, gyro, levers, row["seed"], row["strength"])
        at = core.alarm(walker, gyro, row["seed"], row["strength"])
        got["moves"] = None if at is None else {k: core.recover(at, levers["realistic_0"], m)[0] for k, m in (("knob", None), ("learned", moves))}
        assert json.loads(json.dumps(got)) == row


def test_stage_t_hand_back() -> None:
    walker, gyro = realistic_walker("h1")
    levers, shadow, names, choose = selector.menu("h1"), copy.deepcopy(walker.policy), list(selector.menu("h1")), selector.stage_n2_policy()
    for row in sample(read_trials(RESULTS / "handback-trials.json.gz")["rows"], lambda r: list(r["falls"].values())):
        recent: deque = deque(maxlen=6)
        alarm, _ = to_alarm(build_episode(walker, row["seed"], TEST_STRENGTH["h1"], True), gyro, see=recent.append)
        assert alarm is not None and alarm.row == row["alarm"]
        assert names[int(choose(selector.sense(recent, alarm.command, walker)[None])[0])] == row["pick"]
        assert {arm: handback.outcome(alarm, levers[row["pick"]], arm, shadow) for arm in handback.ARMS} == row["falls"]
