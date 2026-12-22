import json

import pytest

from robot.checkpoint import read_json, read_trials
from robot.recovery.knee import STAGE_O2, tables
from robot.recovery.knee import TRIALS as STAGE_O3
from robot.recovery.notice_moves import MENUS, OUT, TEST_N, TEST_SEED, TRIALS


@pytest.mark.slow
def test_stage_o4_rebuilds_from_its_archive() -> None:
    saved, o2, o3 = (read_trials(p) for p in (TRIALS, STAGE_O2, STAGE_O3))
    assert [r["seed"] for r in saved["test"]] == list(range(TEST_SEED, TEST_SEED + TEST_N))
    practice = [old | {"falls": old["falls"] | knee["falls"] | more["falls"]} for old, knee, more in zip(o2["practice"], o3["added"], saved["added"], strict=True)]
    assert json.loads(json.dumps(tables(practice, saved["test"], MENUS, count_picks=True))) == read_json(OUT)
