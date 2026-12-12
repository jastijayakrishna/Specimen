import copy
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from robot.core import build_episode, realistic_walker, respond, steps, to_alarm
from robot.handback import ARMS, OUT, TEST_N, TEST_SEED, TRIALS, handback, outcome, tables
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu
from robot.walker import DECIMATION


@pytest.mark.parametrize("name", ["realistic_0", "realistic_1", "self_found_1", "with_it_quick"])
def test_hand_back_is_the_first_row_core_steps_lets_go(name: str) -> None:
    choice = menu("h1")[name]
    walker = SimpleNamespace(cmd=None, tempo=None, stiffness=None, crouch=None)
    run = SimpleNamespace(walker=walker, step=lambda **_: {})
    own = np.zeros(3, np.float32)
    normal = [(walker.cmd is own, walker.tempo == DECIMATION and walker.stiffness == 1.0 and walker.crouch == 0.0) for _ in steps(run, choice, np.ones(3), own, 400)]
    assert normal.index((True, True)) == handback(choice) and all(n == (True, True) for n in normal[handback(choice) :])


@pytest.mark.sim
def test_the_arms_are_the_deployed_recovery_and_change_nothing_when_nothing_was_overridden() -> None:
    walker, gyro = realistic_walker("h1")
    levers, shadow = menu("h1"), copy.deepcopy(walker.policy)
    alarm, _ = to_alarm(build_episode(walker, 900_960, TEST_STRENGTH["h1"], True), gyro)
    assert alarm is not None
    for name in ("realistic_0", "self_found_1"):
        assert outcome(alarm, levers[name], "deployed", shadow) == respond(alarm, levers[name])
    ends = []
    for arm in ARMS:
        falls = outcome(alarm, levers["carry_on"], arm, shadow)
        ends.append((falls, walker.policy.hidden_state.clone(), walker.policy.cell_state.clone(), walker.clock))
    assert all(e[0] == ends[0][0] and e[3] == ends[0][3] and torch.equal(e[1], ends[0][1]) and torch.equal(e[2], ends[0][2]) for e in ends)


@pytest.mark.slow
def test_stage_t_rebuilds_from_its_archive() -> None:
    rows = json.loads(gzip.decompress(TRIALS.read_bytes()))["rows"]
    assert [r["seed"] for r in rows] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    assert json.loads(json.dumps(tables(rows))) == json.loads(OUT.read_text())
