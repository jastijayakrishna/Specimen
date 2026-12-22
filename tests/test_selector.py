"""Stage N seeds are fresh, the learned policy falls back to the best single response when readings carry no signal, and the
Stage N and N2 verdicts rebuild from their archives."""

import json

import numpy as np
import pytest

from robot.checkpoint import read_trials
from robot.paths import RESULTS
from robot.recovery.selector import PRACTICE_N, STAGES, TEST_N, cases, cross_validated, tables


def test_stage_n_seed_blocks_are_disjoint():
    seen: set[int] = set()
    for robot in ("g1", "h1"):
        for cohort in ("practice", "test"):
            seeds = {s for s, _ in cases(robot, cohort)}
            assert len(seeds) == (PRACTICE_N if cohort == "practice" else TEST_N) and seen.isdisjoint(seeds)
            assert seeds <= set(range(800_000, 808_000))
            seen |= seeds


def test_single_beats_a_network_on_noise():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(200, 10)).astype(np.float32), (rng.random((200, 4)) < np.array([0.2, 0.4, 0.4, 0.4])).astype(np.float32)
    assert cross_validated(x, y, "single") < cross_validated(x, y, "net")


@pytest.mark.slow
@pytest.mark.parametrize("stage", STAGES)
def test_stage_rebuilds_from_the_archive(stage):
    robots, practice, test = STAGES[stage]
    suffix = "" if stage == "n" else f"-{stage}"
    rows = read_trials(RESULTS / f"selector{suffix}-trials.json.gz")
    for robot in robots:
        assert [(r["seed"], r["strength"]) for r in rows[robot]["practice"]] == [c for p in practice for c in cases(robot, p)]
        assert [r["seed"] for r in rows[robot]["test"]] == [s for s, _ in cases(robot, test)]
    assert json.loads(json.dumps(tables(rows))) == json.loads((RESULTS / f"selector{suffix}.json").read_text())
