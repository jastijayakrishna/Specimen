"""Stage O and P seeds are fresh and disjoint; hidden changes cover every condition; a zero network leaves the knob response alone."""

import numpy as np
import pytest

from robot import new_moves, notice
from robot.selector import cases as stage_n


def test_seed_blocks_are_fresh_and_disjoint():
    blocks = [{s for s, _ in notice.cases(c)} for c in ("practice", "test")] + [set(notice.CALIBRATION)]
    for robot in ("g1", "h1"):
        blocks.append({s for s, _ in new_moves.practice_seeds(robot)})
        blocks.append(set(range(new_moves.TEST_SEED[robot], new_moves.TEST_SEED[robot] + new_moves.TEST_N)))
        blocks += [{s for s, _ in stage_n(robot, c)} for c in ("practice", "test")]
    blocks += [{s for s, _ in stage_n("h1", c)} for c in ("practice2", "test2")]
    seen: set[int] = set()
    for block in blocks:
        assert seen.isdisjoint(block)
        seen |= block
    assert seen <= set(range(800_000, 860_000))


def test_hidden_changes_cover_all_twelve_conditions():
    truths = [notice.truth_of(s) for s, _ in notice.cases("practice")]
    assert len({notice.label(t) for t in truths}) == 12


@pytest.mark.sim
def test_zero_network_is_the_knob_response():
    new_moves.setup("h1", [(900_800 + i, 1.2) for i in range(4)])
    walker, base = new_moves.state["walker"], new_moves.state["base"]
    zero = np.zeros(new_moves.count("h1"))
    knob = [new_moves.score(*new_moves.recover(walker, c, base, None)) for c in new_moves.state["cases"]]
    assert new_moves.evaluate(([zero], list(range(len(knob)))))[0] == knob
