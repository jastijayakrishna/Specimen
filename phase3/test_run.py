from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phase2 import report
from phase2.fixes import FIXES
from phase3 import run
from phase3.learner import Learner
from phase3.run import CELLS, judged, save


def felt(width_m, closed=True, force_n=1.0, rows=400):
    noise = np.random.default_rng(0).normal(0, 0.0005, rows)                # the gripper's reading noise at the nominal level
    force = np.zeros((rows, 6))
    force[:, 0] = force_n
    return {"width": width_m + noise, "close_cmd": np.full(rows, closed), "force": force}


def test_the_robot_judges_a_run_by_what_its_gripper_and_hand_felt():
    assert judged(felt(0.04), 400, 100, 10.0) == (True, False)              # closed on a 4 cm object, gently
    assert judged(felt(0.0), 400, 100, 10.0) == (False, False)              # closed on nothing
    assert judged(felt(0.04, closed=False), 400, 100, 10.0) == (False, False)
    assert judged(felt(0.04, force_n=30.0), 400, 100, 10.0) == (True, True)


def test_a_run_that_a_learner_has_written_and_not_yet_renamed_is_not_read_as_a_finished_run(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "replace", lambda tmp, path: None)             # stopped, or seen by another learner, between the two
    save(tmp_path / "drop_5.npz", {"ok": True})
    assert report.load(tmp_path, "drop") == {}


def test_only_force_after_the_alarm_counts_as_hard_contact():
    s = felt(0.04)
    s["force"][50, 0] = 30.0
    assert judged(s, 400, 100, 10.0) == (True, False)


class Monitor:
    """A stand-in whose alarm comes at row 100 of a run that holds a 4 cm object; the fix is chosen once 105 rows are recorded."""
    def __init__(self, spike_row):
        self.sensed = felt(0.04)
        self.sensed["force"][spike_row, 0] = 30.0

    def check(self, rec):
        pass


def practised(tmp_path, monkeypatch, n, spike_row):
    rec, monitor, learner = SimpleNamespace(rows={"q": [0] * 105}, ctrl={"action": []}), Monitor(spike_row), Learner(tuple(FIXES))

    def episode(env, rec, policy, job, set_name, i, monitor, choose):
        return {"ok": np.True_, "steps": np.int32(80), "alarm_row": np.int32(100), "alarm_name": "bump", "fix": choose(100, "bump"), "fix_steps": np.int32(15), "q": np.zeros((400, 9))}
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setattr(run, "episode", episode)
    monkeypatch.setattr(run, "features", lambda s, row: np.zeros(4))
    return run.practise(n, "PickCube-v1", 0, ("env", rec, "ppo"), monitor, learner, 10.0), learner


def test_practice_goes_through_every_kind_of_scenario_in_turn(tmp_path, monkeypatch):
    seen = [practised(tmp_path, monkeypatch, n, 0)[0] for n in range(2 * len(CELLS))]
    assert [f'{e["world"]}, {e["sabotage"]}' for e in seen] == list(CELLS) * 2 and len(set(CELLS)) == 16


def test_a_fix_is_not_blamed_for_force_from_before_it_could_act(tmp_path, monkeypatch):
    before, learner = practised(tmp_path, monkeypatch, 0, spike_row=103)        # after the alarm row, before the fix was chosen
    after, _ = practised(tmp_path, monkeypatch, 1, spike_row=105)
    assert not before["hard_contact"] and after["hard_contact"]
    assert learner.memory[0][3] and len(learner.memory) == 1                    # the lesson of run 0: the fix worked


def test_a_saved_practice_run_teaches_the_same_lesson_when_it_is_replayed(tmp_path, monkeypatch):
    first, learner = practised(tmp_path, monkeypatch, 0, spike_row=105)
    replayed = Learner(tuple(FIXES))
    again = run.practise(0, "PickCube-v1", 0, None, None, replayed, 10.0)       # no simulator and no monitor: a replay runs nothing
    assert all(np.array_equal(first[k], again[k]) for k in first) and replayed.memory[0][2:] == learner.memory[0][2:] and not replayed.memory[0][3]


def test_the_test_runs_of_a_learner_are_kept_apart_by_how_much_it_had_practised(tmp_path, monkeypatch):
    ran = []

    def episode(env, rec, policy, job, name, i, monitor=None, choose=None):
        ran.append(name)
        return {"ok": np.True_}
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setattr(run, "episode", episode)
    monkeypatch.setattr(run, "TEST_RUNS", 2)
    monkeypatch.setattr(run, "WORLD_RUNS", 1)
    for practice in (100, 5000, 5000):
        run.test("PickCube-v1", 0, practice, ("env", "rec", "ppo"), "monitor", "learner")
    folders = sorted(p.name for p in (tmp_path / "PickCube-v1" / "learner0").iterdir())
    assert folders == ["learned_100", "learned_5000", "learned_world_100", "learned_world_5000"]
    assert len(ran) == 2 * (3 * 2 + 2) + 2                                      # each learner state once, the plain changed-world runs once
