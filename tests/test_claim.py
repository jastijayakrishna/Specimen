"""Tests of the Stage J decisions that do not need a finished simulation. Run from the repo root."""

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot import core
from robot.checkpoint import keep
from robot.core import KNOBS, lever, steps
from robot.recovery import claim
from robot.recovery.alarm import first_alarm, threshold_matching
from robot.recovery.claim import OFF, _paired, ablate, episode_falls, one_walker, trigger_work
from robot.recovery.decide import feature_dim
from robot.recovery.residual import DIM, Residual, adopted_mean, fisher_fewer, replay, residual_rows
from robot.recovery.run import scores
from robot.recovery.sensors import TriggerWatch, actuated_index, blind_row, fit_contact, fit_threshold
from robot.walker import DECIMATION, Walker


def test_one_knob_goes_back_to_off_and_the_other_five_stay() -> None:
    knobs = np.array([0.5, 0.4, 2.0, 1.5, 2.0, 0.5])
    for name, off in OFF.items():
        out = ablate(knobs, name)
        assert out[KNOBS.index(name)] == off
        kept = [i for i in range(6) if i != KNOBS.index(name)]
        np.testing.assert_array_equal(out[kept], knobs[kept])


def test_zero_hold_ablation_executes_the_unchanged_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(claim, "tests_of", lambda robot: {1.5: ([1.5], 90000)})
    monkeypatch.setattr(claim, "sensors", lambda robot: (None, None))
    monkeypatch.setattr(claim, "frozen", lambda robot: np.array([1, 1, 2, 2, 2, 0.5]))
    monkeypatch.setattr(claim, "directory", lambda robot: tmp_path)
    monkeypatch.setattr(claim, "Walker", lambda robot: None)
    monkeypatch.setattr(claim, "keep", lambda path, count, run: run(0))

    def check(walker, seed, mishap, strength, expected, threshold, chosen_levers, horizon):
        command = np.array([0.5, 0.0, 0.0])
        applied = SimpleNamespace()
        run = SimpleNamespace(walker=applied, step=lambda **_: (applied.cmd, applied.tempo, applied.stiffness))
        for name in ("carry_on", "hold_s"):
            actual, tempo, stiffness = next(steps(run, chosen_levers[name], np.ones(3), command, 1))
            np.testing.assert_array_equal(actual, command)
            assert tempo == DECIMATION
            assert stiffness == 1

    monkeypatch.setattr(claim, "alarm_state", check)
    claim.record_knobs("g1", 1.5)


def test_common_clock_counts_unwarned_falls_and_excludes_falls_after_the_cutoff() -> None:
    outcomes = episode_falls([np.nan, np.nan, 0.02, 0.02], [-1, -1, 498, 499], [True, False, False, False])
    np.testing.assert_array_equal(outcomes, [True, False, True, False])


def test_the_gyro_threshold_matches_the_velocity_alarms_count_and_prefers_the_higher_threshold() -> None:
    threshold, hits = threshold_matching(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 2)
    assert hits == 2 and threshold == 3.0
    threshold, hits = threshold_matching(np.array([1.0, 1.0, 1.0]), 0)
    assert hits == 0 and threshold > 1
    threshold, hits = threshold_matching(np.array([1.0, 2.0, 2.0, 4.0]), 2)
    assert (threshold, hits) == (2.0, 1)                       # one alarm and three alarms are equally far from two; the smaller count wins


def test_the_running_alarm_is_the_alarm_from_rescoring_the_log() -> None:
    rng = np.random.default_rng(1)
    rows = [
        {"felt_v": rng.normal(size=3), "gyro": rng.normal(size=3), "phase": float(rng.random()), "foot_force": np.abs(rng.normal(size=2)), "tilt": float(abs(rng.normal()))}
        for _ in range(160)
    ]
    log = {key: np.array([[row[key] for row in rows]]) for key in ("felt_v", "gyro", "phase", "foot_force", "tilt")}
    score = scores(log, np.full((40, 4), 0.25))
    watch = TriggerWatch(0.05, 0.05, 120)
    for row in rows:
        watch.see(row)
    assert watch.rows.get("velocity") == first_alarm(score["velocity"][0], 0.05)
    assert watch.rows.get("gyro") == first_alarm(score["tilt_rate"][0], 0.05)
    assert watch.rows.get("blind") == 120


def test_a_killed_recording_continues_from_its_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "runs.npz"
    died = {"once": True}

    def make(i: int) -> dict[str, int]:
        if i == 3 and died["once"]:
            died["once"] = False
            raise RuntimeError("killed")
        return {"seed": i}

    try:
        keep(path, 5, make)
    except RuntimeError:
        pass
    keep(path, 5, make)
    with np.load(path) as data:
        assert list(data["seed"]) == [0, 1, 2, 3, 4]
    assert not (tmp_path / "runs.partial.npz").exists()


def test_a_torn_last_line_is_not_a_finished_try(tmp_path: Path) -> None:
    path = tmp_path / "residual_0.csv"
    good = ",".join("0" for _ in range(18 + DIM))
    path.write_text(good + "\n1,2,3,\n", encoding="utf-8")
    assert len(residual_rows(path)) == 1


def test_a_torn_residual_tail_is_repaired_before_the_next_append(tmp_path: Path) -> None:
    path = tmp_path / "residual.csv"
    complete = ",".join("0" for _ in range(18 + DIM))
    path.write_bytes((complete + "\n" + complete).encode())
    assert len(residual_rows(path, repair=True)) == 1
    with path.open("a", encoding="utf-8") as file:
        file.write(complete + "\n")
    assert len(residual_rows(path)) == 2


def test_coverage_requires_every_planned_cell(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(claim, "directory", lambda robot: tmp_path)
    monkeypatch.setattr(claim, "tests_of", lambda robot: {1.5: (np.array([1.5, 1.5]), 100), 2: (np.array([2, 2]), 102)})
    np.savez(tmp_path / "triggers_1.5.npz", seed=[100, 101], strength=[1.5, 1.5])
    np.savez(tmp_path / "triggers_2.partial.npz", seed=[102], strength=[2])
    assert claim.completed_cells("g1", "triggers")[1] == {"recorded": 2, "expected": 4, "complete": False}
    np.savez(tmp_path / "triggers_2.npz", seed=[102, 103], strength=[2, 2])
    assert claim.completed_cells("g1", "triggers")[1]["complete"]


def test_two_slots_record_at_once_and_a_third_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAIM_SLOTS", "2")
    monkeypatch.setattr(claim, "DATA", tmp_path)
    with one_walker():
        with one_walker():
            try:
                with one_walker():
                    raise AssertionError("the third recording started")
            except SystemExit as stopped:
                assert "already running" in str(stopped)


def test_a_second_recording_refuses_to_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claim, "DATA", tmp_path)
    with one_walker():
        try:
            with one_walker():
                raise AssertionError("the second recording started")
        except SystemExit as stopped:
            assert "already running" in str(stopped)


def test_a_robot_that_stayed_up_still_counts_as_a_trigger_firing() -> None:
    out = _paired([np.nan, 0.4], [0.5, 0.4], [10, -1], np.random.default_rng(0))
    assert out["alarms"] == 1 and out["runs"] == 2
    assert out["falls_where_it_fired"] == {"response": 0, "carry_on": 1}
    assert out["where_it_fired"]["falls_prevented"] == 1 and out["where_it_fired"]["falls_caused"] == 0


def test_the_velocity_trigger_is_doing_work_only_when_it_prevents_more_falls_than_both_others() -> None:
    def cell(prevented: int) -> dict[str, dict[str, int]]:
        return {"where_it_fired": {"falls_prevented": prevented}}

    assert trigger_work({name: cell(n) for name, n in zip(("velocity", "gyro", "blind"), (10, 4, 3), strict=True)})["doing_work"] is True
    tied = trigger_work({name: cell(n) for name, n in zip(("velocity", "gyro", "blind"), (10, 10, 3), strict=True)})
    assert tied["doing_work"] is False and tied["prevented"]["gyro"] == 10
    assert trigger_work({"velocity": cell(3), "gyro": {}, "blind": cell(1)})["doing_work"] is None


def test_a_blind_alarm_is_fixed_by_the_seed_and_fires_at_the_given_rate() -> None:
    when = [10, 20, 30]
    assert blind_row(3, 0.0, when) == -1 and blind_row(3, 1.0, []) == -1
    rows = [blind_row(seed, 1.0, when) for seed in range(40)]
    assert set(rows) <= set(when) and len(set(rows)) > 1
    fired = [blind_row(seed, 0.25, when) for seed in range(400)]
    assert 70 < sum(row >= 0 for row in fired) < 130
    assert blind_row(5, 0.25, when) == blind_row(5, 0.25, when)


def test_two_watches_keep_their_own_length_and_leave_the_modules_watch_alone() -> None:
    before = core.SHORT_WATCH
    lengths: dict[str, int] = {}

    def watch(name: str, horizon: int) -> None:
        class Body:
            cmd = np.zeros(3)
            tempo = stiffness = crouch = 1

        class Run:
            walker = Body()

            def step(self, **_: bool) -> dict:
                return {}

        lengths[name] = len(list(steps(Run(), lever(), np.zeros(3), np.zeros(3), horizon)))

    threads = [threading.Thread(target=watch, args=("short", 4)), threading.Thread(target=watch, args=("long", 11))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert lengths == {"short": 4, "long": 11} and core.SHORT_WATCH == before


@pytest.mark.sim
def test_the_h1_contact_fit_uses_its_ankle_and_does_not_ask_for_an_ankle_roll() -> None:
    h1_model, g1_model = Walker("h1").model, Walker("g1").model
    assert actuated_index(h1_model, "left", "ankle_roll") is None and actuated_index(h1_model, "right", "ankle_roll") is None
    assert actuated_index(h1_model, "left", "ankle_pitch") == 4 and actuated_index(h1_model, "right", "knee") == 8
    assert actuated_index(g1_model, "left", "ankle_roll") == 5 and actuated_index(g1_model, "left", "ankle_pitch") == 4
    runs, steps_n, down = 6, 4, np.array([0, 1, 0, 1, 1, 0], dtype=bool)
    force = np.zeros((runs, steps_n, 2))
    force[:, :, 0] = force[:, :, 1] = down[:, None]
    torque = np.zeros((runs, steps_n, h1_model.nu))
    knee = [actuated_index(h1_model, side, "knee") for side in ("left", "right")]
    assert all(index is not None for index in knee)
    for index in knee:
        assert index is not None
        torque[:, :, index] = np.where(down[:, None], 5.0, 0.1)
    for index in (actuated_index(h1_model, side, "ankle_pitch") for side in ("left", "right")):
        assert index is not None
        torque[:, :, index] = 1.0
    spec = fit_contact(h1_model, {"foot_force": force, "torque": torque}, fit=runs)
    assert spec["joint"] == "knee" and spec["indices"] == knee and spec["balanced_accuracy"] == 1


def test_the_contact_threshold_separates_a_loaded_foot_from_an_unloaded_one() -> None:
    torque = np.array([0.1, 0.2, 5.0, 6.0, 0.1, 7.0])
    down = np.array([0, 0, 1, 1, 0, 1], dtype=bool)
    threshold, accuracy = fit_threshold(torque, down)
    assert accuracy == 1 and 0.2 < threshold <= 5


def test_a_rewarded_sample_moves_the_mean_toward_itself_and_confirmation_does_not_adopt_a_tie() -> None:
    policy = Residual(lr=0.5, sigma=1.0)
    x = np.zeros(policy.w.shape[1])
    _, sample, z = policy.sample(x, np.random.default_rng(0))
    before = policy.mean.copy()
    policy.update(x, sample, z, 1.0)
    assert np.dot(policy.mean - before, sample - z) > 0
    rows = np.zeros((4, 18 + policy.w.shape[1]))
    rows[:, 0] = [10, 11, 12, 13]                 # even seeds are the mean action
    rows[:, 2] = 1
    rows[:, 3] = 100
    rows[:, 4] = [np.nan, np.nan, 0.2, 0.2]        # each rule stays up once and falls once
    assert not adopted_mean(rows)
    rows = np.zeros((40, rows.shape[1]))
    rows[:, 0] = np.arange(40)
    rows[:, 2] = 1
    rows[:, 3] = 100
    rows[:, 4] = np.where(np.arange(40) % 2 == 0, np.nan, 0.2)   # the mean action stays up on all 20; doing nothing falls on all 20
    assert adopted_mean(rows)
    assert fisher_fewer(18, 20, 10, 20) < 0.05


def test_the_h1_residual_reads_its_own_51_alarm_numbers() -> None:
    assert feature_dim(12) == 57 and feature_dim(10) == 51
    policy = Residual(dim=51)
    x = np.linspace(-1, 1, 51)
    knobs, sample, z = policy.sample(x, np.random.default_rng(0))
    policy.update(x, sample, z, 1.0)
    row = np.concatenate([[1, 1.5, 0, 10, np.nan, 1.0], sample, z, np.tanh(x)])
    again = replay(row[None, :])
    assert again.w.shape == (6, 51) and np.allclose(again.mean, policy.mean)
    assert knobs.shape == (6,)


def test_replaying_saved_tries_repeats_the_update() -> None:
    policy = Residual()
    x = np.linspace(-1, 1, policy.w.shape[1])
    knobs, sample, z = policy.sample(x, np.random.default_rng(4))
    policy.update(x, sample, z, 1.0)
    row = np.concatenate([[1, 1.5, 0, 80, np.nan, 1], sample, z, x])
    again = replay(row[None, :])
    np.testing.assert_allclose(again.mean, policy.mean)
    np.testing.assert_allclose(again.w, policy.w)
    assert knobs.shape == (6,)
    nudge = np.concatenate([[2, 1.5, 1, 80, np.nan, 1], sample + 3, z, x])   # a confirmation try, even with a sample that would move the mean
    held = replay(np.vstack([row, nudge]))
    np.testing.assert_allclose(held.mean, policy.mean)
    np.testing.assert_allclose(held.w, policy.w)
    held.freeze()
    refused = False
    try:
        held.update(x, sample + 3, z, 1.0)
    except RuntimeError:
        refused = True
    assert refused
    np.testing.assert_allclose(held.mean, policy.mean)
    np.testing.assert_allclose(held.w, policy.w)


def test_residual_recorder_resumes_to_identical_trials_and_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claim, "SEARCH", 5)
    monkeypatch.setattr(claim, "CONFIRM", 4)
    monkeypatch.setattr(claim, "Walker", lambda robot: SimpleNamespace(model=SimpleNamespace(nu=12)))
    monkeypatch.setattr(claim, "sensors", lambda robot: (None, None))
    monkeypatch.setattr(claim, "tests_of", lambda robot: {1.0: ([1.0], 99)})
    stop_seed: int | None = None

    def state(walker, seed, mishap, strength, expected, threshold, chosen_levers, horizon=None):
        if seed == stop_seed:
            raise InterruptedError
        x = np.linspace(-1, 1, DIM) + (seed % 3)
        moves = [choose(x) for choose in chosen_levers.values()]
        return {"seed": seed, "alarm_row": 101, "x": x, "fall_s": np.array([np.nan if move[1] >= 15 else 0.4 for move in moves])}

    monkeypatch.setattr(claim, "alarm_state", state)
    for label in ("continuous", "restarted"):
        folder = tmp_path / label
        folder.mkdir()
        monkeypatch.setattr(claim, "directory", lambda robot, folder=folder: folder)
        if label == "restarted":
            for offset in (2, 7):
                stop_seed = claim.RESIDUAL_SEED["g1"] + offset
                with pytest.raises(InterruptedError):
                    claim.record_residual("g1", 0)
        stop_seed = None
        claim.record_residual("g1", 0)
    paths = [tmp_path / name / "residual_0.csv" for name in ("continuous", "restarted")]
    assert paths[0].read_bytes() == paths[1].read_bytes()
    with np.load(paths[0].with_name("residual_0_test.npz")) as first, np.load(paths[1].with_name("residual_0_test.npz")) as other:
        for field in first.files:
            np.testing.assert_equal(first[field], other[field])


@pytest.mark.parametrize("dropout, expected_alarm", [(30, None), (120, 122)])
def test_gyro_dropout_scores_only_the_affected_windows(dropout, expected_alarm):
    from robot.recovery.run import windowed

    gyro = np.zeros(160)
    gyro[dropout] = np.nan
    batch = windowed(gyro[None, :])[0]
    watch = TriggerWatch(1.0, 1.0, None)
    for value in gyro:
        watch.see({"felt_v": np.zeros(3), "gyro": [value, 0.0]})
    assert batch[-1] == watch.tilt[-1] == 0.0
    assert first_alarm(batch, 1.0) == watch.rows.get("gyro") == expected_alarm
