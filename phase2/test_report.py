import numpy as np

from phase2 import report


def test_mishap_runs_count_where_the_mishap_landed_on_the_plain_policy_and_arms_are_compared_seed_by_seed(tmp_path):
    def save(arm, i, ok, landed=True, alarm_row=-1, fix_steps=0):
        folder = tmp_path / "J" / arm
        folder.mkdir(parents=True, exist_ok=True)
        log = {} if arm == "none" else {"alarm_row": np.int32(alarm_row), "fix_steps": np.int32(fix_steps)}
        np.savez(folder / f"bump_{i}.npz", ok=np.bool_(ok), steps=np.int32(40 if ok else 200), mishap_applied=landed, **log)

    for arm in ("timer", "home", "lift"):
        save(arm, 0, arm != "timer", alarm_row=90, fix_steps=6)     # seed 0: the plain policy fails; home and lift save it
        save(arm, 1, arm != "home", alarm_row=50, fix_steps=6)      # seed 1: the plain policy succeeds; home loses it
        save(arm, 2, True)                                          # seed 2: the bump never landed on the plain policy
        save(arm, 3, False, alarm_row=70)                           # seed 3: an alarm, and a fix with nothing to do
    for i, ok, landed in ((0, False, True), (1, True, True), (2, True, False), (3, False, True)):
        save("none", i, ok, landed)
    save("home", 4, True)                                           # seed 4: not run in every arm
    out = report.table("J", tmp_path)
    assert list(out) == ["bump"]                                    # no clean or drop runs: no entries
    bump = out["bump"]
    assert bump["counted"] == 3
    assert [bump[arm]["succeeded"] for arm in ("none", "timer", "home", "lift")] == [1, 1, 1, 2]
    assert bump["none"]["median_seconds_when_succeeded"] == 2.0 and "alarms" not in bump["none"]
    assert bump["home"]["vs_none"]["difference"] == 0.0 and bump["lift"]["vs_none"]["difference"] == 1 / 3
    assert bump["home"]["successes_lost"] == 1 and bump["lift"]["successes_lost"] == 0
    assert bump["home"]["alarms"] == 3 and bump["home"]["fixes"] == 2
    low, high = bump["lift"]["vs_none"]["ci95"]
    assert 0.0 <= low <= 1 / 3 <= high <= 1.0
    assert bump["home_vs_timer"]["difference"] == 0.0
