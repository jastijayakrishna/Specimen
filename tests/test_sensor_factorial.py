"""Tests for power planning, sample caps, factorial contrasts, and frozen plan checks."""

import itertools
from pathlib import Path

import pytest
from scipy.stats import binom, binomtest

from robot.recovery.sensor_factorial import FACTOR_N, factorial_contrasts, freeze_plan, paired_power, plan_count


def test_power_agrees_with_explicit_paired_outcome_enumeration() -> None:
    count, discordance, effect = 10, 0.30, 0.10
    positive = (discordance + effect) / (2 * discordance)
    enumerated = sum(
        binom.pmf(disagree, count, discordance) * binom.pmf(prevented, disagree, positive)
        for disagree, prevented in itertools.product(range(count + 1), repeat=2)
        if 0 < disagree and prevented <= disagree and binomtest(prevented, disagree).pvalue <= 0.05
    )
    assert paired_power(count, discordance, effect) == pytest.approx(enumerated)


def test_cap_reports_the_power_it_can_actually_supply() -> None:
    plan = plan_count(8)
    assert plan["n"] == 256 and plan["capped"]
    assert plan["n_for_five_points"] > plan["n"]
    assert plan["power_for_five_points"] < 0.8
    assert plan["effect_for_80pct_power"] > 0.05


def test_factorial_contrasts_keep_the_shared_episode_as_unit() -> None:
    same = {"gyro": {"fall": False}, "velocity": {"fall": False}}
    caused = {"gyro": {"fall": False}, "velocity": {"fall": True}}
    cells = {key: [same] * FACTOR_N for key in ("exact", "contact", "noise", "both")}
    cells["both"] = [caused] * FACTOR_N
    result = factorial_contrasts(cells)
    assert result["estimated_minus_exact"]["effect"] == -0.5
    assert result["noise_on_minus_off"]["effect"] == -0.5
    assert result["interaction"] == {"effect": -1, "ci95": [-1, -1]}


def test_frozen_plan_accepts_the_same_interval_after_json_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    plan = {"ci95": (-1.0, 1.0)}
    assert freeze_plan(path, plan) == {"ci95": [-1.0, 1.0]}
    assert freeze_plan(path, plan) == {"ci95": [-1.0, 1.0]}
    with pytest.raises(ValueError, match="changed"):
        freeze_plan(path, {"ci95": (0.0, 1.0)})


@pytest.mark.parametrize("fall,fall_row", [("false", None), (False, 17), (True, None)])
def test_summary_rejects_ambiguous_fall_records(fall, fall_row):
    from robot.recovery.validation import summary

    with pytest.raises(ValueError, match="carry_on.*42"):
        summary([{"seed": 42, "carry_on": {"fall": fall, "fall_row": fall_row}}])


def test_summary_rejects_duplicate_trials():
    from robot.recovery.validation import summary

    with pytest.raises(ValueError, match="distinct seeds"):
        summary([{"seed": 2}, {"seed": 2}])
