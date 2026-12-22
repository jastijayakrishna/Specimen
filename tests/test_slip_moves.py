import json

import pytest

from robot.checkpoint import read_json, read_trials
from robot.recovery.slip_moves import OUT, TEST_N, TEST_SEED, TRIALS, tables


@pytest.mark.slow
def test_stage_sf_rebuilds_from_its_archive() -> None:
    rows = read_trials(TRIALS)
    assert [r["seed"] for r in rows] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    saved = read_json(OUT)
    assert json.loads(json.dumps(tables(rows, saved["calibration"]))) == {k: v for k, v in saved.items() if k not in ("training", "theta")}
