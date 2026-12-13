import gzip
import json

import pytest

from robot.checkpoint import read_json
from robot.core import realistic_walker, respond
from robot.new_moves import alarm
from robot.second_recovery import OUT, TEST_N, TEST_SEED, TRIALS, recover, tables
from robot.selector import menu


@pytest.mark.sim
def test_without_a_second_recovery_the_run_is_the_first_recovery_exactly() -> None:
    walker, gyro = realistic_walker("h1")
    levers = menu("h1")
    for seed in (900_970, 900_971, 900_972):
        at = alarm(walker, gyro, seed, 1.5)
        assert at is not None
        for name in ("realistic_0", "self_found_0"):
            assert recover(at, levers[name], levers["realistic_0"], None) == respond(at, levers[name])


@pytest.mark.slow
def test_stage_z_rebuilds_from_its_archive() -> None:
    rows = json.loads(gzip.decompress(TRIALS.read_bytes()))
    assert [r["seed"] for r in rows] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    saved = read_json(OUT)
    assert json.loads(json.dumps(tables(rows, saved["calibration"]))) == saved
