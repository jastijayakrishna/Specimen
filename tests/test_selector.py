"""Stage N seeds are fresh and the learned policy falls back to the best single response when readings carry no signal."""

import numpy as np

from robot.selector import PRACTICE_N, TEST_N, cases, cross_validated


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
