"""Every robot of the headline stages is drawn again from its seed and must be the archived one: its build, its wear, its faults."""

import json
from typing import Any

import numpy as np
import pytest

from robot import ageing, ageing_worlds, fleet, identify_sensed2
from robot import stethoscope as st
from robot.checkpoint import read_trials
from robot.stages import identify


def plain(x: Any) -> Any:
    return json.loads(json.dumps(x))


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_every_robot_is_drawn_again_from_its_seed(robot: str) -> None:
    torque = st.quiet_torques(robot)
    ag, base = read_trials(ageing.TRIALS)[robot], ageing.BASE[robot]
    rng = np.random.default_rng([base, 1])
    assert ag["torque"] == torque and plain([ageing.life(rng, robot, torque, base + c) for c in range(ageing.ROBOTS)]) == ag["bodies"]
    worlds = [(w, name, ageing_worlds.TRIALS, ageing_worlds.ROBOTS) for w, name in enumerate(ageing_worlds.WORLDS)]
    for w, name, archive, robots in [*worlds, (len(worlds), "heat", ageing_worlds.TRIALS2, ageing_worlds.ROBOTS2)]:
        saved, base = read_trials(archive)[robot], ageing_worlds.BASE[robot] + 1_000_000 * w
        rng = np.random.default_rng([base, 1])
        assert plain([ageing_worlds.life(rng, robot, torque, base + c, name) for c in range(robots)]) == (saved if "bodies" in saved else saved[name])["bodies"], (w, name)
    xf = read_trials(fleet.TRIALS)[robot]
    counts = {"healthy": fleet.CALIBRATION + fleet.HEALTHY} | fleet.KNOWN | fleet.FOREIGN
    assert plain(fleet.fleet(robot, torque, fleet.BASE[robot], counts)) == xf["units"]
    sn2 = read_trials(identify_sensed2.TRIALS)[robot]
    assert plain(identify.conditions(torque, identify_sensed2.BASE[robot])) == sn2["conditions"][: -identify_sensed2.CALIBRATION]


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_every_archive_holds_all_the_pushes_and_checks_its_protocol_asked_for(robot: str) -> None:
    ag = read_trials(ageing.TRIALS)[robot]
    assert {np.shape(f) for f in ag["falls"].values()} == {(ageing.ROBOTS, 1 + len(ageing.PUSHED), ageing.PUSHES)}
    assert [[r["age"] for r in x[k]] for x in ag["lives"] for k in ("self", "never")] == [[0.0, *ageing.CHECKS]] * (2 * ageing.ROBOTS)
    for world in read_trials(ageing_worlds.TRIALS)[robot].values():
        assert {np.shape(f) for f in world["falls"].values()} == {(ageing_worlds.ROBOTS, ageing_worlds.PUSHES)}
        assert [[r["age"] for r in x["self"]] for x in world["lives"]] == [list(ageing_worlds.CHECKS)] * ageing_worlds.ROBOTS
    assert {np.shape(f) for f in read_trials(ageing_worlds.TRIALS2)[robot]["falls"].values()} == {(ageing_worlds.ROBOTS2, ageing_worlds.PUSHES)}
