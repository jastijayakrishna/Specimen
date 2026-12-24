"""Golden master: saved pushes re-simulated must give their archived outcomes exactly.

The archive, not the code, is the authority: when the code is restructured, these trials must still come out the same."""

import json
from typing import Any

import numpy as np
import pytest

from robot import ageing, ageing_rivals, ageing_worlds, arms, fleet, identify_sensed2, real_g1, retrained, twin, twin_mismatch
from robot import stethoscope as st
from robot.checkpoint import read_json, read_trials
from robot.stages import coin_flip, hidden_damage

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_cf_every_replay_of_a_push(robot: str) -> None:
    row = next(r for r in read_trials(coin_flip.TRIALS)[robot]["1.5"] if r["alarm"] is not None)
    assert coin_flip.push((robot, 1.5, row["seed"])) == row


@pytest.mark.parametrize(("robot", "kind", "level"), [("g1", "strength", 0.5), ("h1", "friction", 1.0)])
def test_stage_dv_damage_hidden_from_the_owner(robot: str, kind: str, level: float) -> None:
    saved, name = read_json(hidden_damage.OUT)[robot], f"{kind} {level}"
    rows = read_trials(hidden_damage.TRIALS)[robot][name]
    for row in [*rows[:2], next(r for r in rows if r["alone"] != r["knob"])]:
        assert hidden_damage.push((robot, kind, level, saved["strength"], row["seed"])) == row
    assert json.loads(json.dumps(hidden_damage.quiet((robot, kind, level, hidden_damage.QUIET_SEED)))) == saved["walks"][name][0]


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


def test_stage_am_a_corrected_robot_with_its_arms_still_out_and_as_learned(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t, torque = read_trials(arms.TRIALS), read_trials(ageing.TRIALS)["g1"]["torque"]
    monkeypatch.setattr(arms, "PUSHES", 6)
    worn = ageing.aged(t["bodies"][1], 1.0, torque, np.random.default_rng([arms.BASE, 1, 101]))
    own = ageing.Correction(tuple(t["lives"][1]["self"][-1]["loss"]), tuple(t["lives"][1]["self"][-1]["friction"]))
    for name, move in (("still", None), ("out", arms.Out()), ("trained", arms.network(t["theta"]))):
        assert arms.pushed((worn, own, move, arms.BASE + 10_100)) == t["falls"]["corrected"][name][1][:6], name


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


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_ah_wear_that_feeds_on_heat(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    world, torque = list(ageing_worlds.WORLDS).index("heat"), read_trials(ageing.TRIALS)[robot]["torque"]
    t, base = read_trials(ageing_worlds.TRIALS)[robot]["heat"], ageing_worlds.BASE[robot] + 1_000_000 * world
    monkeypatch.setattr(ageing_worlds, "CHECKS", ageing_worlds.CHECKS[:2])
    life = ageing_worlds.lived((robot, 1, t["bodies"][1], torque, "heat", base, {"self": 1.0, "never": None}))
    assert json.loads(json.dumps(life)) == {"robot": 1} | {k: t["lives"][1][k][:2] for k in ("self", "never")}
    assert t["bodies"][0] == ageing_worlds.life(np.random.default_rng([base, 1]), robot, torque, base, "heat")


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stages_tw2_and_tm2_a_robot_is_identified_and_pushed_and_so_are_its_twins(robot: str) -> None:
    t, sensed = read_trials(twin.TRIALS2)[robot], read_trials(identify_sensed2.TRIALS)[robot]
    a, b = np.flatnonzero(np.isin(t["kind"], ["strength", "friction"]))[:2].tolist()
    for model, saved in (("exact", t["fits"]), ("wrong", read_trials(twin_mismatch.files("tm2")[1])[robot]["fits"])):
        fits = [twin_mismatch.fitted((robot, c, sensed["conditions"][c], sensed["torque"], model)) for c in (a, b)]
        assert [f["walked"] for f in fits] == [saved[c]["walked"] for c in (a, b)]
        for k in ("lambda", "friction", "payload"):                     # every fit is saved less the same calibration mean
            assert np.allclose(np.subtract(fits[0][k], fits[1][k]), np.subtract(saved[a][k], saved[b][k]), rtol=0, atol=1e-9), (model, k)
    base = twin.BASE[robot]
    assert [st.pushed((robot, sensed["conditions"][a], base + 10_000 + i)) for i in range(6)] == t["falls"][a][:6]
    assert [st.pushed((robot, twin.twin(t["fits"][a]), base + 20_000 + i)) for i in range(6)] == t["twin_falls"][a][:6]


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_xf_a_physx_robot_is_identified_and_pushed_and_so_is_its_twin(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sapien")
    t, base = read_trials(fleet.TRIALS)[robot], fleet.BASE[robot]
    assert fleet.fleet(robot, t["torque"], base, {"healthy": 2}) == t["units"][:2]
    a, b = [i for i, falls in enumerate(t["falls"]) if falls and t["twins"][i]][:2]
    fits = [fleet.identified((robot, c, t["units"][c], t["torque"], t["seeds"], base)) for c in (a, b)]
    for fit, saved in zip(fits, (t["fits"][a], t["fits"][b]), strict=True):
        assert all(fit[k] == saved[k] for k in ("fell", "gait", "left"))
    for k in ("lambda", "friction", "payload"):
        assert np.allclose(np.subtract(fits[0][k], fits[1][k]), np.subtract(t["fits"][a][k], t["fits"][b][k]), rtol=0, atol=1e-9), k
    monkeypatch.setattr(st, "PUSHES", 6)
    assert fleet.pushed((robot, t["units"][a], base)) == t["falls"][a][:6]
    assert fleet.twinned((robot, twin.twin(t["fits"][a]), t["seeds"])) == {"gait": t["twins"][a]["gait"], "falls": t["twins"][a]["falls"][:6]}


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
