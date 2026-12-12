"""Checks for policy feedback, held-out scoring and frame recovery."""

import numpy as np
import pytest

from robot.adapt import ROTATIONS, FrameWalker, correction, policy
from robot.checkpoint import read_json
from robot.speed_transfer import ARCHIVE, TARGET, push


@pytest.mark.parametrize("turns", range(4))
def test_feedback_corrects_only_after_observing_motion(turns):
    prior = [{"alarm": 105, "falls": {"stiff": False}}]
    assert policy("adapt", prior, []) == ("stiff", 0)
    measured = ROTATIONS[turns] @ [0.7, 0.08]
    history = [{"velocity": measured.tolist()}]
    assert policy("adapt", prior, history) == ("stiff", -turns % 4)
    assert policy("reuse", prior, history) == ("stiff", 0)


def test_fall_feedback_ignores_misses_and_switches_after_an_alarmed_fall():
    prior = [{"alarm": 105, "falls": {"stiff": False}}]
    history = [{"alarm": None, "falls": {"stiff": True}}, *prior]
    assert policy("fall_only", prior, history) == ("stiff", 0)
    history.append({"alarm": 125, "falls": {"stiff": True}})
    assert policy("fall_only", prior, history) == ("stiff", 2)


def test_ambiguous_motion_does_not_select_an_arbitrary_rotation():
    assert correction([]) == correction([[0.01, -0.01]]) == correction([[np.nan, 0]]) == 0


@pytest.mark.sim
def test_direction_estimate_on_unseen_errors_and_normal_walking():
    spec = read_json(ARCHIVE)["g1"]["both"]
    walker = FrameWalker(0)
    walker.estimate_contact(spec["contact_fit"]["indices"], spec["contact_fit"]["thresholds"])
    for turns in range(4):
        walker.rotation = ROTATIONS[turns]
        push(walker, 624000 + turns, TARGET, 1.25, spec["calibration"]["gyro"], ["carry_on"])
        assert correction(walker.samples) == -turns % 4


@pytest.mark.parametrize("degrees", [180, 90])
def test_rebuild_all_decisions_and_scores_from_trial_records(degrees):
    from robot.adapt import CHECKS, METHODS, SOURCE, label, summarize
    from robot.paths import RESULTS

    study = read_json(RESULTS / f"adapt-{degrees}.json")
    plan, trials = study["plan"], study["trials"]
    assert plan["turns"] * 90 == degrees
    source = read_json(SOURCE)["trials"]
    seen = set()
    assert len(trials["blocks"]) == 4
    for i, block in enumerate(trials["blocks"]):
        prior = source[f"source-{i}"]
        for method in METHODS:
            rows = block["history"][method]
            assert [r["seed"] for r in rows] == list(range(block["first"], block["first"] + 5))
            for j, row in enumerate(rows):
                choice, turns = policy(method, prior, rows[:j], row["seed"])
                assert list(row["falls"]) == [choice] and row["turns"] == turns
            assert block["policies"][method] == [label(policy(method, prior, rows[:n])) for n in CHECKS]
        seeds = set(range(block["first"], block["first"] + 5))
        assert seen.isdisjoint(seeds)
        seen.update(seeds)
    for key in ("test", "quiet"):
        first, n = plan[key]
        seeds = list(range(first, first + n))
        assert [r["seed"] for r in trials[key]] == seeds
        assert seen.isdisjoint(seeds)
        seen.update(seeds)
    assert summarize(trials["blocks"], trials["test"], trials["quiet"]) == study["result"]


@pytest.mark.sim
def test_learned_mapping_restores_the_original_command_on_a_save_and_a_harm():
    from robot.adapt import move
    from robot.realistic_search import realistic_walker

    normal, gyro = realistic_walker("g1")
    shifted = FrameWalker(2)
    shifted.contact_estimate = normal.contact_estimate
    push(shifted, 621000, TARGET, 1.25, gyro, ["quicker"])
    mapping = correction(shifted.samples)
    menu = {"before": move("quicker", 0), "after": move("quicker", mapping)}
    for seed, expected in [(622000, False), (622018, True)]:
        reference = push(normal, seed, TARGET, 1.25, gyro, ["quicker"])
        replay = push(shifted, seed, TARGET, 1.25, gyro, menu, menu=menu)
        assert replay["alarm"] == reference["alarm"]
        assert replay["falls"]["after"] == reference["falls"]["quicker"] == expected
        assert replay["falls"]["before"] != expected
