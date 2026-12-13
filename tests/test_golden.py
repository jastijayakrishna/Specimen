"""Golden master: a sample of every realistic-sensing archive re-simulated must give the archived outcome exactly.

The archive, not the code, is the authority: when the code is restructured, these trials must still come out the same.
Each sample is the first two pushes of a cohort and the first push on which the choices disagree."""

import copy
import csv
import gzip
import json
from collections import deque
from typing import Any

import numpy as np
import pytest

from robot import baselines, core, handback, limits, new_moves, notice, selector, validation
from robot.core import build_episode, realistic_walker, to_alarm
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH, branches

pytestmark = pytest.mark.slow


def archive(name: str) -> Any:
    return json.loads(gzip.decompress((RESULTS / name).read_bytes()))


def sample(rows: list[Any], outcomes: Any) -> list[Any]:
    """The first two rows and the first whose outcomes are not all the same."""
    split = next(r for r in rows if len(set(map(str, outcomes(r)))) > 1)
    return [*rows[:2], split]


@pytest.mark.parametrize(("robot", "file", "cohort"), [("g1", "selector-trials", "test"), ("h1", "selector-trials", "test"), ("h1", "selector-n2-trials", "practice")])
def test_stage_n_reading_and_every_choice(robot: str, file: str, cohort: str) -> None:
    walker, gyro = realistic_walker(robot)
    levers = selector.menu(robot)
    for row in sample(archive(f"{file}.json.gz")[robot][cohort], lambda r: [f is None for f in r["falls"].values()]):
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
    saved = archive("notice-trials.json.gz")
    assert notice.calibrated("none") == saved["calibration"]["none"]
    thresholds = {k: v["gyro"] for k, v in saved["calibration"].items()}
    body = notice.Body()
    for row in sample(saved["test"], lambda r: [f is None for f in r["falls"].values()]):
        assert json.loads(json.dumps(notice.episode(body, thresholds, row["seed"], row["strength"]))) == row


def test_stage_p_knob_and_learned_moves() -> None:
    saved = json.loads(new_moves.OUT.read_text())["h1"]
    for row in sample(saved["test"]["rows"], lambda r: [r.get("knob"), r.get("learned")]):
        assert json.loads(json.dumps(new_moves.test_case(("h1", row["seed"], saved["theta"])))) == row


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


@pytest.mark.parametrize("key", ["r", "s", "sl"])
def test_stages_r_s_and_sl_torque_and_speed_limits_and_delay(key: str) -> None:
    stage = limits.STAGES[key]
    saved = archive(stage.trials.name)
    gyro = saved["calibration"]["gyro"]
    theta = json.loads(new_moves.OUT.read_text())["h1"]["theta"]
    walker, levers = core.limited(stage.lag, stage.speed), selector.menu("h1")
    moves = new_moves.network(new_moves.unpack(np.array(theta), "h1"), walker)
    for row in sample(saved["rows"], lambda r: [f is None for f in r["falls"].values()]):
        got = selector.case(walker, gyro, levers, row["seed"], row["strength"])
        at = new_moves.alarm(walker, gyro, row["seed"], row["strength"])
        got["moves"] = None if at is None else {k: new_moves.recover(at, levers["realistic_0"], m)[0] for k, m in (("knob", None), ("learned", moves))}
        assert json.loads(json.dumps(got)) == row



def test_stage_t_hand_back() -> None:
    walker, gyro = realistic_walker("h1")
    levers, shadow, names, choose = selector.menu("h1"), copy.deepcopy(walker.policy), list(selector.menu("h1")), selector.stage_n2_policy()
    for row in sample(archive("handback-trials.json.gz")["rows"], lambda r: list(r["falls"].values())):
        recent: deque = deque(maxlen=6)
        alarm, _ = to_alarm(build_episode(walker, row["seed"], TEST_STRENGTH["h1"], True), gyro, see=recent.append)
        assert alarm is not None and alarm.row == row["alarm"]
        assert names[int(choose(selector.sense(recent, alarm.command, walker)[None])[0])] == row["pick"]
        assert {arm: handback.outcome(alarm, levers[row["pick"]], arm, shadow) for arm in handback.ARMS} == row["falls"]
