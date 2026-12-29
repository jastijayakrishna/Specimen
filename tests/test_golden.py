"""Golden master: saved pushes re-simulated must give their archived outcomes exactly.

The archive, not the code, is the authority: when the code is restructured, these trials must still come out the same."""

import json
from typing import Any

import numpy as np
import pytest

from robot import (
    ageing,
    ageing_calendar,
    ageing_everyday,
    ageing_motors,
    ageing_rivals,
    ageing_stronger,
    ageing_worlds,
    informed,
    real_g1,
    real_g1_loads,
    repeated,
    retrained,
    simulated,
)
from robot.checkpoint import read_trials
from robot.paths import ROOT

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_the_unit_of_friction_is_measured_again(robot: str) -> None:
    assert np.mean([simulated.quiet_torque(robot, seed) for seed in range(5)], 0).round(3).tolist() == simulated.quiet_torques(robot)


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_ag_a_robot_reads_its_wear_and_is_pushed_with_and_without_its_correction(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t = read_trials(ageing.TRIALS)[robot]
    body, torque, saved = t["bodies"][1], t["torque"], t["lives"][1]
    monkeypatch.setattr(ageing, "CHECKS", ageing.CHECKS[:1])
    monkeypatch.setattr(ageing, "PUSHES", 6)
    life = ageing.lived((robot, 1, body, torque))
    assert life == {"robot": 1, "new": saved["new"]} | {k: [{**r, "loss": tuple(r["loss"]), "friction": tuple(r["friction"])} for r in saved[k][:2]] for k in ("self", "never")}
    worn = ageing.aged(body, 1.0, torque, np.random.default_rng([ageing.BASE[robot], 1, 102]))
    for arm in ("reflex", "self", "bare", "fleet"):
        z = ageing.fleet_reading(t["lives"], 1.0) if arm == "fleet" else ageing.correction("self" if arm == "bare" else arm, body, 1.0, torque, saved)
        for name, falls in ageing.tried((robot, 1, worn, 1.0, arm, z)).items():
            assert falls == t["falls"][name][1][2][:6], name


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_ar_the_same_robot_with_the_fixes_that_read_nothing(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t, saved = read_trials(ageing.TRIALS)[robot], read_trials(ageing_rivals.TRIALS)[robot]["falls"]
    monkeypatch.setattr(ageing, "PUSHES", 8)
    worn = ageing.aged(t["bodies"][0], 1.0, t["torque"], np.random.default_rng([ageing.BASE[robot], 0, 102]))
    for arm, z in (("stiffer", ageing_rivals.Stiffer()), ("integral", ageing_rivals.Integral()), ("other", ageing.correction("self", t["bodies"][0], 1.0, t["torque"], t["lives"][1]))):
        assert ageing.tried((robot, 0, worn, 1.0, arm, z))[arm] == saved[arm][0][2][:8], arm


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_rm_a_robot_with_realistic_motors_reads_itself_and_is_pushed(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t = read_trials(ageing_motors.TRIALS)[robot]
    body, torque, share = t["bodies"][1], t["torque"], t["share"]
    monkeypatch.setattr(ageing, "CHECKS", ageing.CHECKS[:1])
    monkeypatch.setattr(ageing, "PUSHES", 6)
    worn = ageing_motors.aged(body, 1.0, torque, [ageing_motors.BASE[robot], 1, 102])
    for arm in ageing_motors.ARMS:
        life = t["lives"].get(arm, [None, []])[1]
        if arm == "repaired":
            assert json.loads(json.dumps(ageing_motors.lived((robot, 1, body, torque, arm, share)))) == life[:2]
        now = next((x for x in life if x["age"] == 1.0), {"loss": (), "friction": ()})
        assert ageing_motors.tried((robot, worn, ageing_motors.correction(arm, now["loss"], now["friction"], share, torque))) == t["falls"][arm][1][2][:6], arm


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_el_a_robot_reads_itself_with_a_load_and_is_pushed_hard_and_softly(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t = read_trials(ageing_everyday.TRIALS)[robot]
    body, torque, share, life = t["bodies"][1], t["torque"], t["share"], t["lives"]["everyday"][1]
    monkeypatch.setattr(ageing_everyday, "CHECKS", ageing_everyday.CHECKS[:2])
    monkeypatch.setattr(ageing, "PUSHES", 6)
    base = ageing_everyday.BASE[robot]
    lived = json.loads(json.dumps(ageing_everyday.lived((robot, base, 1, body, torque, "everyday", share))))
    assert [{k: v for k, v in x.items() if k != "heat"} for x in lived] == life[:2]          # that stage did not save the heat
    worn = ageing_everyday.day(robot, base, 1, body, torque, 102, 1.0)
    for arm in ageing_everyday.ARMS:
        z = ageing_everyday.told(arm, body, t["lives"].get(arm, [[], []])[1], 1.0, share, torque)
        assert ageing_everyday.tried((robot, base, worn, z)) == t["falls"][arm][1][2][:6], arm


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_sc_a_robot_corrects_harder_with_its_own_or_the_average_reading(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t, average = read_trials(ageing_stronger.TRIALS)[robot], read_trials(ageing_calendar.TRIALS)[robot]
    body, torque, share, base = t["bodies"][1], t["torque"], t["share"], ageing_stronger.BASE[robot]
    fleet = {arm: ageing_calendar.average(t["lives"][arm]) for arm in ageing_calendar.ARMS}
    z = ageing_everyday.told("stronger", body, fleet["stronger"], 1.0, share, torque)
    assert ageing_calendar.heat((robot, base, 1, body, torque, z)) == average["heat"]["stronger"][1]
    monkeypatch.setattr(ageing_everyday, "CHECKS", ageing_everyday.CHECKS[:2])
    monkeypatch.setattr(ageing, "PUSHES", 6)
    assert json.loads(json.dumps(ageing_everyday.lived((robot, base, 1, body, torque, "stronger", share)))) == t["lives"]["stronger"][1][:2]
    worn = ageing_everyday.day(robot, base, 1, body, torque, 102, 1.0)
    for falls, readings in ((t["falls"], {arm: lives[1] for arm, lives in t["lives"].items()}), (average["falls"], fleet)):
        for arm in falls:
            z = ageing_everyday.told(arm, body, readings.get(arm, []), 1.0, share, torque)
            assert ageing_everyday.tried((robot, base, worn, z)) == falls[arm][1][2][:6], arm


def test_stage_tl_the_told_and_the_untold_walker_read_themselves_and_are_pushed(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t = read_trials(informed.TRIALS)
    body, torque, share = t["bodies"][1], t["torque"], t["share"]
    minds = {"shipped": None} | {k: (np.array(b["weights"], np.float32), t["gyro"][k]) for k, b in t["brains"].items()}
    monkeypatch.setattr(ageing_everyday, "CHECKS", ageing_everyday.CHECKS[:2])
    monkeypatch.setattr(ageing, "PUSHES", 6)
    try:
        assert json.loads(json.dumps(informed.lived(("g1", minds["told"], True, 1, body, torque, share)))) == t["lives"]["own"][1][:2]
        worn = ageing_everyday.day("g1", informed.BASE, 1, body, torque, 102, 1.0)
        for arm, (network, _, _) in informed.ARMS.items():
            lives = t["lives"][informed.READERS[network]]
            z = informed.told(arm, lives, ageing_calendar.average(lives), 1, 1.0, share, torque)
            assert informed.pushed(("g1", minds[network], worn, z)) == t["falls"][arm][1][2][:6], arm
    finally:
        informed.use("g1", None)


def test_stage_tr_the_second_training_walks_reads_itself_and_is_pushed(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t, before = read_trials(repeated.TRIALS), read_trials(informed.TRIALS)
    body, torque, share = t["bodies"][1], t["torque"], t["share"]
    minds = repeated.networks(np.array(t["brain"]["weights"], np.float32), t["gyro"])
    x, y = (np.array(w, float) - informed.widened(retrained.shipped("g1")[0], 12) for w in (t["brain"]["weights"], before["brains"]["untold"]["weights"]))
    assert f"(cosine {x @ y / np.linalg.norm(x) / np.linalg.norm(y):.2f})" in (ROOT / "report" / "notes.md").read_text(encoding="utf-8")
    monkeypatch.setattr(ageing_everyday, "CHECKS", ageing_everyday.CHECKS[:2])
    monkeypatch.setattr(ageing, "PUSHES", 6)
    try:
        assert json.loads(json.dumps(repeated.lived((repeated.BASE, minds["second"], 1, body, torque, share)))) == t["lives"]["second"][1][:2]
        worn = ageing_everyday.day("g1", repeated.BASE, 1, body, torque, 102, 1.0)
        for arm, mind in minds.items():
            reading = informed.reading(t["lives"][arm], [], "own", 1, 1.0)
            assert reading is not None
            assert repeated.pushed((repeated.BASE, mind, worn, informed.correcting(*reading, share, torque, False))) == t["falls"][arm][1][2][:6], arm
    finally:
        informed.use("g1", None)


def test_stage_wr_the_trained_walker_with_and_without_its_reading_and_at_home(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t, aged = read_trials(retrained.TRIALS)["g1"], read_trials(ageing.TRIALS)["g1"]
    monkeypatch.setattr(ageing, "PUSHES", 6)
    body, torque, brain = aged["bodies"][1], aged["torque"], (np.array(t["weights"], np.float32), t["gyro"])
    worn, own = ageing.aged(body, 1.0, torque, np.random.default_rng([ageing.BASE["g1"], 1, 102])), ageing.correction("self", body, 1.0, torque, t["lives"][1])
    for arm, z in (("trained", None), ("both", own)):
        assert retrained.pushed(("g1", brain, 1, worn, 1.0, arm, z)) == t["falls"][arm][1][2][:6], arm
    for arm, mind in (("reflex", None), ("trained", brain)):
        assert retrained.pushed(("g1", mind, 1, retrained.at_home(worn), 1.0, arm, None)) == t["home"][arm][1][2][:6], arm
    retrained.use("g1", None)                                   # or the next test's G1 would still walk with the trained network


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_ah_wear_that_feeds_on_heat(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    world, torque = list(ageing_worlds.WORLDS).index("heat"), read_trials(ageing.TRIALS)[robot]["torque"]
    t, base = read_trials(ageing_worlds.TRIALS)[robot]["heat"], ageing_worlds.BASE[robot] + 1_000_000 * world
    monkeypatch.setattr(ageing_worlds, "CHECKS", ageing_worlds.CHECKS[:2])
    life = ageing_worlds.lived((robot, 1, t["bodies"][1], torque, "heat", base, {"self": 1.0, "never": None}))
    assert json.loads(json.dumps(life)) == {"robot": 1} | {k: t["lives"][1][k][:2] for k in ("self", "never")}
    assert t["bodies"][0] == ageing_worlds.life(np.random.default_rng([base, 1]), robot, torque, base, "heat")


def test_stage_rg_a_real_recording_gives_its_saved_reading() -> None:
    paths = sorted(real_g1.LOGS.glob(f"{real_g1.WALKING['10871']}*"))
    if not paths or not real_g1.MODEL.exists():
        pytest.skip("needs the real G1 recordings: report/reproduce.md")
    t, torque, clips = read_trials(real_g1.TRIALS), np.array(read_trials(ageing.TRIALS)["g1"]["torque"]), []
    late: dict[str, Any] = t["rg2"]["lag"]["10871"]
    for path in paths:
        clip = real_g1.recorded(path)
        assert round(real_g1.lag(clip), 4) == late[path.name]
        clips += [clip] if late[path.name] <= real_g1.LATE else []
        if len(real_g1.checks(clips)) > real_g1.FIRST + 1:
            break
    for stage, air in (("rg2", ()), ("rg3", real_g1.ANKLES)):
        new, (i, start) = real_g1.first(clips, torque, air), real_g1.checks(clips)[real_g1.FIRST]
        assert real_g1.change(clips[i], start, torque, new, air=air) == t[stage]["quiet"]["own"][0]


def test_stage_rl_a_real_recording_with_wear_and_a_load_gives_its_saved_reading() -> None:
    paths = sorted(real_g1.LOGS.glob(f"{real_g1.WALKING['11083']}*"))
    if not paths or not real_g1.MODEL.exists():
        pytest.skip("needs the real G1 recordings: report/reproduce.md")
    aged = read_trials(ageing.TRIALS)["g1"]
    clips = [real_g1_loads.possible(real_g1.recorded(path, real_g1_loads.points())) for path in paths]
    saved = {case: rows[:3] for case, rows in read_trials(real_g1_loads.TRIALS)["possible only"]["11083"].items()}
    assert {case: rows[:3] for case, rows in real_g1_loads.tried(clips, np.array(aged["torque"]), aged["bodies"][:1]).items()} == saved
