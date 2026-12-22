import json

import pytest

from robot.checkpoint import read_json, read_trials
from robot.recovery.delay_choice import OUT, TEST_N, TEST_SEED, TRIALS, tables


@pytest.mark.slow
def test_stage_x_rebuilds_from_its_archive() -> None:
    rows = read_trials(TRIALS)
    assert [r["seed"] for r in rows["test"]] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    assert json.loads(json.dumps(tables(rows["practice"], rows["test"]))) == read_json(OUT)
