import gzip
import json

import numpy as np
import pytest

from robot.arm_moves import OUT, TEST_N, TEST_SEED, TRIALS, armed, recover, shapes, tables, unpack
from robot.checkpoint import read_json
from robot.core import HORIZON, respond
from robot.new_moves import alarm
from robot.selector import menu


@pytest.mark.sim
def test_a_network_that_outputs_nothing_leaves_the_knob_response_exactly() -> None:
    walker, base = armed(), menu("g1")["realistic_0"]
    theta = np.random.default_rng(0).normal(0, 1, sum(int(np.prod(s)) for s in shapes(walker)))
    layers = unpack(theta, walker)
    layers[2][:], layers[3][:] = 0, 0
    for seed in (900_960, 900_961, 900_962):
        at = alarm(walker, 0.6, seed, 1.3)
        assert at is not None
        fall = respond(at, base)
        assert recover(at, base, None) == recover(at, base, layers) == (fall is not None, 1.0 if fall is None else (fall - at.row) / (HORIZON - at.row - 1))


@pytest.mark.slow
def test_stage_w_rebuilds_from_its_archive() -> None:
    rows = json.loads(gzip.decompress(TRIALS.read_bytes()))
    assert [r["seed"] for r in rows] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    saved = read_json(OUT)
    assert json.loads(json.dumps(tables(rows, saved["calibration"]))) == {k: v for k, v in saved.items() if k not in ("training", "theta")}
