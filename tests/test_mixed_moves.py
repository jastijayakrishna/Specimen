import json

import pytest

from robot.checkpoint import read_json, read_trials
from robot.recovery.mixed_moves import OUT, TEST_N, TESTS, TRIALS, tables


@pytest.mark.slow
def test_stage_y_rebuilds_from_its_archive() -> None:
    rows = read_trials(TRIALS)
    for test, (_, first) in TESTS.items():
        assert [r["seed"] for r in rows[test]] == list(range(first, first + TEST_N))
    saved = read_json(OUT)
    assert json.loads(json.dumps(tables(rows))) == {k: v for k, v in saved.items() if k not in ("training", "theta")}
