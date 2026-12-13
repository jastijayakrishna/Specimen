"""Stage O and P seeds are fresh and disjoint; hidden changes cover every condition; a zero network leaves the knob response alone;
the Stage O and P verdicts rebuild from their archives."""

import gzip
import json

import numpy as np
import pytest

from robot import baselines, new_moves, notice
from robot.paths import RESULTS
from robot.selector import cases as stage_n
from robot.stats import compare


def test_seed_blocks_are_fresh_and_disjoint():
    blocks = [{s for s, _ in notice.cases(c)} for c in notice.COHORTS] + [set(notice.CALIBRATION)]
    for robot in ("g1", "h1"):
        blocks.append({s for s, _ in new_moves.practice_seeds(robot)})
        blocks.append(set(range(new_moves.TEST_SEED[robot], new_moves.TEST_SEED[robot] + new_moves.TEST_N)))
        blocks += [{s for s, _ in stage_n(robot, c)} for c in ("practice", "test")]
    blocks += [{s for s, _ in stage_n("h1", c)} for c in ("practice2", "test2")]
    blocks += [set(range(baselines.TEST_SEED, baselines.TEST_SEED + baselines.TEST_N)), set(baselines.QUIET)]
    seen: set[int] = set()
    for block in blocks:
        assert seen.isdisjoint(block)
        seen |= block
    assert seen <= set(range(800_000, 860_000))


def test_hidden_changes_cover_all_twelve_conditions():
    truths = [notice.truth_of(s) for s, _ in notice.cases("practice")]
    assert len({notice.label(t) for t in truths}) == 12


@pytest.mark.slow
def test_stage_o_rebuilds_from_the_archive():
    archive = json.loads(gzip.decompress((RESULTS / "notice-trials.json.gz").read_bytes()))
    assert [(r["seed"], r["strength"]) for r in archive["practice"]] == notice.cases("practice")
    assert [r["seed"] for r in archive["test"]] == [s for s, _ in notice.cases("test")]
    rebuilt = notice.tables(archive["practice"], archive["test"], archive["calibration"])
    assert json.loads(json.dumps(rebuilt)) == json.loads((RESULTS / "notice.json").read_text())


def test_stage_p_verdict_rebuilds_from_the_rows():
    test = json.loads((RESULTS / "new-moves.json").read_text())["h1"]["test"]
    rows = test["rows"]
    assert [r["seed"] for r in rows] == list(range(new_moves.TEST_SEED["h1"], new_moves.TEST_SEED["h1"] + new_moves.TEST_N))
    knob, learned = (np.array([r[k] for r in rows]) for k in ("knob", "learned"))
    assert {"knob": int(knob.sum()), "learned": int(learned.sum())} == test["falls"]
    assert compare(learned, knob, np.random.default_rng(0)) == test["learned_vs_knob"]


def test_stage_q_verdicts_rebuild_from_the_rows():
    from robot import baselines

    saved = json.loads(baselines.OUT.read_text())
    rows = saved["test"]["rows"]
    assert [r["seed"] for r in rows] == list(range(baselines.TEST_SEED, baselines.TEST_SEED + baselines.TEST_N))
    fell = {k: np.array([r[k] for r in rows]) for k in saved["test"]["falls"]}
    assert {k: int(v.sum()) for k, v in fell.items()} == saved["test"]["falls"]
    rng = np.random.default_rng(0)
    assert {k: compare(fell["learned"], fell[k], rng) for k in saved["test"]["learned_vs"]} == saved["test"]["learned_vs"]
    for k, v in saved["verdicts"].items():
        c = saved["test"]["learned_vs"][k]
        assert v["learned_better"] == (c["difference_in_fall_rate"] < 0 and c["mcnemar_p"] < baselines.ALPHA)


@pytest.mark.sim
def test_zero_network_is_the_knob_response():
    new_moves.setup("h1", [(900_800 + i, 1.2) for i in range(4)])
    base = new_moves.state["base"]
    zero = np.zeros(new_moves.count("h1"))
    knob = [new_moves.score(*new_moves.recover(c, base, None)) for c in new_moves.state["cases"]]
    assert new_moves.evaluate(([zero], list(range(len(knob)))))[0] == knob


@pytest.mark.slow
@pytest.mark.parametrize("key", ["r", "s", "sl"])
def test_stages_r_s_and_sl_rebuild_from_their_archives(key: str) -> None:
    from robot import limits

    stage = limits.STAGES[key]
    archive = json.loads(gzip.decompress(stage.trials.read_bytes()))
    assert [r["seed"] for r in archive["rows"]] == list(range(stage.test_seed, stage.test_seed + limits.TEST_N))
    rebuilt = limits.tables(archive["rows"], archive["calibration"])
    assert json.loads(json.dumps(rebuilt)) == json.loads(stage.out.read_text())


@pytest.mark.slow
def test_stage_o2_rebuilds_from_the_archive():
    archive = json.loads(gzip.decompress((RESULTS / "notice-o2-trials.json.gz").read_bytes()))
    assert [r["seed"] for r in archive["test"]] == [s for s, _ in notice.cases("test2")]
    rebuilt = notice.tables(archive["practice"], archive["test"], archive["calibration"])
    assert json.loads(json.dumps(rebuilt)) == json.loads((RESULTS / "notice-o2.json").read_text())
