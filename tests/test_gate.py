import gzip
import json

import numpy as np
import pytest

from robot.checkpoint import read_json
from robot.gate import DEFAULT, OUT, TEST_N, TEST_SEED, TRIALS, gated, tables
from robot.selector import menu


def test_the_gate_switches_only_when_the_best_beats_the_default_by_more_than_the_margin() -> None:
    names = list(menu("h1"))
    default = names.index(DEFAULT)
    p = np.full((3, len(names)), 0.5)
    p[0, default], p[0, 1] = 0.4, 0.38       # best beats the default by 0.02
    p[1, default], p[1, 2] = 0.4, 0.30       # by 0.10
    p[2, default] = 0.1                      # the default is best
    assert gated(p, 0.0).tolist() == [1, 2, default]
    assert gated(p, 0.05).tolist() == [default, 2, default]
    assert gated(p, 0.30).tolist() == [default] * 3


@pytest.mark.slow
def test_stage_v_rebuilds_from_its_archive() -> None:
    rows = json.loads(gzip.decompress(TRIALS.read_bytes()))["rows"]
    assert [r["seed"] for r in rows] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    saved = read_json(OUT)
    assert json.loads(json.dumps(tables(rows, saved["margin"]))) == saved
