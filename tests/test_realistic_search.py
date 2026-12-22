from robot.recovery import realistic_search as k
from robot.recovery.self_found import CONFIRM, PRACTICES, SEARCH


def test_seed_blocks_are_disjoint_and_sweep_skips_the_test_strength():
    for robot in k.TEST_STRENGTH:
        blocks = [range(k.PRACTICE_SEED[robot] + n * (SEARCH + CONFIRM), k.PRACTICE_SEED[robot] + (n + 1) * (SEARCH + CONFIRM)) for n in range(PRACTICES)]
        blocks += [range(k.TEST_SEED[robot], k.TEST_SEED[robot] + k.TEST_N), range(k.TEST_SEED[robot] + 500, k.TEST_SEED[robot] + 500 + k.QUIET_N)]
        blocks += [range(k.SWEEP_SEED[robot] + 200 * i, k.SWEEP_SEED[robot] + 200 * i + k.SWEEP_N) for i in range(len(k.SWEEP[robot]))]
        seeds = [seed for block in blocks for seed in block]
        assert len(seeds) == len(set(seeds))
        assert k.TEST_STRENGTH[robot] not in k.SWEEP[robot] and len(k.SWEEP[robot]) == 2
    everything = [s for r in k.TEST_STRENGTH for s in (*range(k.PRACTICE_SEED[r], k.PRACTICE_SEED[r] + PRACTICES * (SEARCH + CONFIRM)), *range(k.TEST_SEED[r], k.TEST_SEED[r] + 540), *range(k.SWEEP_SEED[r], k.SWEEP_SEED[r] + 328), *range(k.CARRY_SEED[r], k.CARRY_SEED[r] + PRACTICES * CONFIRM))]
    assert len(everything) == len(set(everything))
