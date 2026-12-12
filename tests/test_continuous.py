"""Verify preservation of state, paired schedules and independently replayed falls."""

import pytest

from report.check_continuous import check_walks, ledger
from robot.checkpoint import read_json
from robot.continuous import CALIBRATION, METHODS, PILOT, STAGE_M, STREAMS, schedule, summarize
from robot.paths import RESULTS


def test_stage_m_seeds_are_fresh_and_disjoint():
    def seeds(study):
        return [r["seed"] for i in range(study["streams"]) for r in schedule(i, study)]

    stage_m = seeds(STAGE_M)
    assert len(set(stage_m)) == len(stage_m)
    assert set(stage_m) <= set(range(762000, 774000))
    assert set(stage_m).isdisjoint(seeds(PILOT)) and set(stage_m).isdisjoint(CALIBRATION)


def test_stage_m_thresholds_and_verdict_rebuild_from_the_archive():
    from robot.continuous import stage_m
    from robot.sensors import threshold_matching

    study = read_json(RESULTS / "continuous-m.json")
    for gain, calibration in study["calibration"].items():
        assert threshold_matching(calibration["peaks"], 3) == (calibration["gyro"], calibration["hits"])
        assert [study["plan"]["gyro"][arm] for arm, g in STAGE_M["arms"].items() if str(g) == gain][0] == calibration["gyro"]
    assert stage_m(study["streams"], study["plan"]["reference"]) == study["summary"]


def test_randomized_schedule_has_six_unannounced_changes_and_distinct_seeds():
    seeds = set()
    for i in range(STREAMS):
        rows = list(schedule(i))
        assert sum(row["attempt"] == 1 for row in rows) == 7
        assert sum(row["attempt"] == 6 for row in rows) == 7
        for r in rows:
            assert r["seed"] not in seeds
            seeds.add(r["seed"])
    assert len(seeds) >= 200


def test_all_falls_and_feedback_reconstruct_from_the_archive():
    study = read_json(RESULTS / "continuous.json")
    assert ledger(study) == (RESULTS.parent / "report" / "continuous-failures.md").read_text(encoding="utf-8")
    rows = [r for s in study["streams"] for r in s]
    for row in rows:
        for method in METHODS:
            record = row[method]
            assert ("audit" in record) == (record["fall"] is not None)
    first_change = next(r for r in rows if r["phase"] == 2 and r["attempt"] == 1)
    first_change["gain"] = -1
    with pytest.raises(ValueError, match="discarded memory"):
        summarize(study["streams"], study["plan"]["reference"])


def test_uninterrupted_windows_reproduce_without_switch_labels():
    data = read_json(RESULTS / "continuous-walk.json")
    assert len(data["records"]) == STREAMS
    check_walks(data)
    data["records"][0]["adaptive"]["windows"][1]["gain"] = -1
    with pytest.raises(ValueError, match="without feedback"):
        check_walks(data)
