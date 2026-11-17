"""Keep the research report's result table and headline claims tied to saved runs."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
REPORT = (ROOT / "docs/report.md").read_text(encoding="utf-8")
RESULTS = ROOT / "experiments"
HUMANOID = RESULTS / "step7_humanoid/results"
RECOVERY = json.loads((HUMANOID / "self_found.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("label", "g1", "h1"), [
    ("Unchanged walking policy", "carry_on", "carry_on"),
    ("Dummy intervention", "dummy_0", "dummy_0"),
    ("Best previously evaluated hand-written response on these episodes", "quicker", "with_it_quick"),
    ("Practice 1", "self_found_0", "self_found_0"),
    ("Practice 2", "self_found_1", "self_found_1"),
    ("Practice 3", "self_found_2", "self_found_2"),
])
def test_recovery_table_matches_the_ten_second_results(label, g1, h1):
    counts = [RECOVERY[robot]["watched_10_s"]["falls"][method] for robot, method in (("g1", g1), ("h1", h1))]
    assert f"| {label} | {counts[0]} | {counts[1]} |" in REPORT


@pytest.mark.parametrize("robot", ["g1", "h1"])
def test_headline_matches_the_saved_practices_and_test_outcomes(robot):
    recorded = RECOVERY[robot]
    watch = recorded["watched_10_s"]
    count = watch["alarm_states"]
    assert count == watch["runs"] == 600
    assert f"Across {count} paired test pushes per robot" in REPORT
    assert all(practice["adopted"] for practice in recorded["practices"].values())
    falls = [watch["falls"][name] for name in recorded["practices"]]
    assert f'{watch["falls"]["carry_on"]} to {min(falls)}–{max(falls)} on Unitree {robot.upper()}' in REPORT
    rates = [-100 * watch["against_carry_on"][name]["difference_in_fall_rate"] for name in recorded["practices"]]
    assert f"{min(rates):.1f}–{max(rates):.1f}" in REPORT


def test_arm_timing_comparison_matches_the_saved_results():
    path = RESULTS / "step2_recover/results/PickCube-v1_placebo.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    successes = result["succeeded"]
    assert f'{successes["catch"]["all"]} successes versus {successes["none"]["all"]} of {result["runs"]["all"]}' in REPORT
    assert f'The same move at blind timing achieved {successes["random_time_matched"]["all"]}.' in REPORT


def test_grasp_replication_reports_the_shuffled_memory_comparison():
    path = RESULTS / "step8_pick/results/live5.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    real = result["memory"]["late_hard_things_search_tries_against_no_memory"]["mean"]
    shuffled = result["wrong"]["late_hard_things_search_tries_against_no_memory"]["mean"]
    comparison = result["memory"]["late_hard_things_search_tries_against_wrong_memory"]
    low, high = comparison["ci95"]
    assert f"memory saved **{-real:.2f} search tries**" in REPORT
    assert f"shuffled signatures saved **{-shuffled:.2f} tries**" in REPORT
    assert f"**{comparison['mean']:+.2f} tries**" in REPORT
    assert f"**−{-low:.2f} to +{high:.2f}**" in REPORT
    assert not result["pass_rule"]["5_recognition_by_feel_fewer_late_search_tries_than_the_wrong_memory"]


@pytest.mark.parametrize(("outcome", "label"), [("failures", "failed"), ("successes", "successful")])
def test_franka_result_aggregates_the_saved_action_counts(outcome, label):
    path = RESULTS / "step6_real_robot/results/detection.json"
    actions = json.loads(path.read_text(encoding="utf-8"))
    counts = [action[f"test_{outcome}"] for action in actions.values()]
    flagged = sum(count["flagged"] for count in counts)
    total = sum(count["of"] for count in counts)
    assert f"**{flagged} of {total} {label} segments**" in REPORT
