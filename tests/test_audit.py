"""Regression tests for the errors the 2026-12-21 audit found: each fails if its error returns."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from robot.checkpoint import Checkpoint, write_trials
from robot.core import realistic_walker
from robot.paths import RESULTS
from robot.recovery import evolve, ppo
from robot.stats import above, at_least, flag_rule
from robot.stethoscope import DANGER
from robot.walker import fallen


@pytest.mark.parametrize(("falls", "dangerous"), [(15, False), (16, True), (17, True)])
def test_danger_at_exactly_ten_points_counts_however_the_difference_was_rounded(falls: int, dangerous: bool) -> None:
    robot, healthy = np.r_[np.ones(89 + falls), np.zeros(71 - falls)], np.r_[np.ones(89), np.zeros(71)]
    assert bool(at_least(robot.mean() - healthy.mean(), DANGER)) is dangerous
    assert bool(at_least((robot - healthy).mean(), DANGER)) is dangerous


def test_the_flag_line_is_strict_and_ignores_rounding() -> None:
    assert not above(0.05, 0.05) and not above(0.15 - 0.1, 0.05) and above(0.0501, 0.05)


def test_missing_evidence_never_passes_a_flag_verdict() -> None:
    assert flag_rule(0.8, 0.1, 0.0)
    assert not flag_rule(None, 0.0) and not flag_rule(0.9, None) and not flag_rule(0.79, 0.0) and not flag_rule(0.9, 0.11)


def test_a_non_finite_state_is_a_fall() -> None:
    assert fallen(np.nan, 0.1) and fallen(0.75, np.nan) and fallen(np.inf, 0.1) and fallen(0.75, np.inf)
    assert fallen(np.array([0.75, np.nan]), np.array([0.1, 0.1])).tolist() == [False, True]


def test_equal_fitness_teaches_the_evolution_strategy_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evolve, "GENERATIONS", 3)
    evolve.evolve(Checkpoint(tmp_path / "es.json", {}), "theta", np.zeros(5), np.random.default_rng(0),
                  lambda thetas, ids: np.ones((len(thetas), len(ids))), np.arange(10, 100), list(range(10)), 0.1, 0.05, "test")
    assert all(np.array_equal(g["theta"], np.zeros(5)) for g in Checkpoint(tmp_path / "es.json", {}).rows["generations"])


def test_trial_archives_refuse_nan_and_leave_no_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_trials(tmp_path / "t.json.gz", {"falls": [0.1, float("nan")]})
    assert list(tmp_path.iterdir()) == []


def test_a_restored_ppo_state_carries_on_exactly(tmp_path: Path) -> None:
    def parts() -> tuple:
        net, critic = torch.nn.Linear(3, 2), torch.nn.Linear(3, 1)
        log_std = torch.nn.Parameter(torch.zeros(2))
        return net, critic, torch.optim.Adam([*net.parameters(), log_std, *critic.parameters()]), log_std, np.random.default_rng(1), []

    net, critic, optimiser, log_std, rng, _ = parts()
    rng.random(3)
    torch.rand(3)
    ppo.save(tmp_path / "state.pt", net, critic, optimiser, log_std, rng, [{"iteration": 0}])
    expected = rng.random(), torch.rand(1).item()
    again = parts()
    ppo.restore(tmp_path / "state.pt", *again)
    assert (again[4].random(), torch.rand(1).item()) == expected and again[5] == [{"iteration": 0}]
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), again[0].state_dict().values(), strict=True))


def test_robots_without_a_twin_are_counted() -> None:
    result = json.loads((RESULTS / "twin2.json").read_text(encoding="utf-8"))
    assert [result[r]["no_fit"] for r in ("h1", "g1")] == [3, 1]


@pytest.mark.sim
def test_an_upright_robot_whose_orientation_is_rounded_has_no_tilt() -> None:
    walker = realistic_walker("h1")[0]
    walker.reset(np.zeros(3, np.float32))
    walker.advance = lambda m, d: d.qpos.__setitem__(slice(3, 7), [1.0000001, 0, 0, 0])
    assert walker.step(observe=False)["tilt"] == 0


@pytest.mark.parametrize("stage", ["twin", "twin-mismatch", "twin-physics"])
def test_each_twin_confusion_matrix_is_rebuilt_from_its_per_robot_predictions(stage: str) -> None:
    exact = json.loads((RESULTS / "twin.json").read_text(encoding="utf-8"))
    result = json.loads((RESULTS / f"{stage}.json").read_text(encoding="utf-8"))
    for robot in ("h1", "g1"):
        labels = exact[robot]["conditions"]
        if stage == "twin":
            scored = [(c["dangerous"], c["twin"]) for c in labels if c["silent"] and c["kind"] != "healthy" and c["twin"] is not None]
        else:
            scored = [(c["dangerous"], p) for c, p in zip(labels, result[robot]["conditions"], strict=True) if p is not None]
        flagged = [(d, p > 0.05 + 1e-9) for d, p in scored]
        counts = {"dangerous_flagged": sum(d and f for d, f in flagged), "dangerous_missed": sum(d and not f for d, f in flagged),
                  "other_flagged": sum(f and not d for d, f in flagged), "other_cleared": sum(not (d or f) for d, f in flagged)}
        recorded = result[robot]["twin"]["confusion"]
        assert {k: recorded[k] for k in counts} == counts
        assert recorded["precision"] == round(counts["dangerous_flagged"] / (counts["dangerous_flagged"] + counts["other_flagged"]), 4)


@pytest.mark.sim
@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_a_mass_change_refreshes_the_mass_constants_and_leaves_the_push_force_fixed(robot: str) -> None:
    from robot import stethoscope as st

    nominal = st.damaged(robot, {"kind": "healthy", "joint": None})
    push, total = nominal.push_mass, nominal.model.body_mass.sum()
    assert np.isclose(nominal.model.body_subtreemass[0], total)
    for benign in ({"payload": 2.5}, {"masses": 7}):
        w = st.damaged(robot, {"kind": "payload", "joint": None, "benign": benign})
        assert np.isclose(w.model.body_subtreemass[0], w.model.body_mass.sum()) and w.push_mass == push
    w = st.damaged(robot, {"kind": "healthy", "joint": None})
    assert np.isclose(w.model.body_subtreemass[0], total)


@pytest.mark.sim
def test_the_identification_walk_records_nothing_a_real_robot_cannot_sense() -> None:
    from robot import identify_sensed as sn
    from robot.core import realistic_walker

    walker, _ = realistic_walker("h1")
    assert set(sn.walked(walker, 0, False)) == {"qpos", "qvel", "qacc", "ctrl", "body"}


@pytest.mark.sim
def test_no_identification_model_change_survives_into_another_variant_or_robot() -> None:
    from robot import identify_sensed as sn
    from robot import identify_sensed2 as sn2
    from robot.core import realistic_walker

    walkers = {r: realistic_walker(r)[0] for r in ("h1", "g1")}
    fresh = {r: w.model.body_mass.copy() for r, w in walkers.items()}

    def heavier(plain: Any, heavy: Any) -> None:
        plain.body_mass[:] *= 1.1
        heavy.body_mass[:] *= 1.1

    for robot, variant in (("h1", None), ("h1", ("heavier", heavier)), ("h1", None), ("g1", None), ("h1", None)):
        sn2.prepared(robot, walkers[robot], variant)
        expected = fresh[robot] * (1.1 if variant else 1.0)
        assert sn.nominal["robot"] == robot and np.allclose(sn.nominal["plain"].body_mass, expected)
        assert np.isclose(sn.nominal["plain"].body_subtreemass[0], expected.sum())
