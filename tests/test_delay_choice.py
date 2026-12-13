import gzip
import json

import pytest

from robot.checkpoint import read_json
from robot.delay_choice import OUT, TEST_N, TEST_SEED, TRIALS, tables


@pytest.mark.slow
def test_stage_x_rebuilds_from_its_archive() -> None:
    rows = json.loads(gzip.decompress(TRIALS.read_bytes()))
    assert [r["seed"] for r in rows["test"]] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    assert json.loads(json.dumps(tables(rows["practice"], rows["test"]))) == read_json(OUT)
