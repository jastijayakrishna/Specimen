import gzip
import json

import pytest

from robot.checkpoint import read_json
from robot.delay_moves import OUT, TEST_N, TESTS, TRIALS, tables


@pytest.mark.slow
def test_stage_u_rebuilds_from_its_archive() -> None:
    rows = json.loads(gzip.decompress(TRIALS.read_bytes()))
    assert {t: [r["seed"] for r in rows[t]] for t in TESTS} == {t: list(range(first, first + TEST_N)) for t, (_, first) in TESTS.items()}
    saved = read_json(OUT)
    assert json.loads(json.dumps(tables(rows))) == {k: saved[k] for k in (*TESTS, "success")}
