import gzip
import json

import pytest

from robot.checkpoint import read_json
from robot.knee import OUT, STAGE_O2, TEST_N, TEST_SEED, TRIALS, tables


@pytest.mark.slow
def test_stage_o3_rebuilds_from_its_archive() -> None:
    saved, o2 = json.loads(gzip.decompress(TRIALS.read_bytes())), json.loads(gzip.decompress(STAGE_O2.read_bytes()))
    assert [r["seed"] for r in saved["test"]] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    practice = [old | {"falls": old["falls"] | more["falls"]} for old, more in zip(o2["practice"], saved["added"], strict=True)]
    result = read_json(OUT)
    assert json.loads(json.dumps(tables(practice, saved["test"]))) == {k: v for k, v in result.items() if k != "calibration"}
